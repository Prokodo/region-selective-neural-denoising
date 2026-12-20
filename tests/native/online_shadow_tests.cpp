#include "OnlineShadow.h"
#include "SpatialGeometry.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace Falcor::contention_pilot::online_shadow;
using namespace OptixDenoiserSpatial;

namespace {

constexpr double kTolerance = 1e-10;
using TileSet = std::array<uint32_t, 4>;

int gChecks = 0;
int gFailures = 0;

void check(bool condition, const char* expression, int line) {
    ++gChecks;
    if (!condition) {
        ++gFailures;
        std::cerr << "FAIL line " << line << ": " << expression << '\n';
    }
}

void checkNear(double actual, double expected, const char* expression, int line) {
    check(std::abs(actual - expected) <= kTolerance, expression, line);
}

#define CHECK(expression) check((expression), #expression, __LINE__)
#define CHECK_NEAR(actual, expected) checkNear((actual), (expected), #actual " ~= " #expected, __LINE__)

std::vector<double> orderedEight() {
    return {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
}

constexpr uint32_t makeMask(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return (1u << a) | (1u << b) | (1u << c) | (1u << d);
}

Observation makeVisibleObservation(uint64_t sourceFrame, uint64_t availableFrame, uint64_t queryLag) {
    Observation observation;
    observation.sourceFrameIndex = sourceFrame;
    observation.availableFrameIndex = availableFrame;
    observation.queryLagFrames = queryLag;
    observation.valid = true;
    return observation;
}

Snapshot makeSnapshot(double runCostUs = 15000.0) {
    Snapshot snapshot;
    snapshot.decisionFrameIndex = 7;
    snapshot.reuseHistoryValid = true;
    snapshot.reuseHistoryAge = 0;
    snapshot.reuseInputsValid = true;

    for (uint64_t frame = 0; frame < kHistorySize; ++frame) {
        Observation observation;
        observation.sourceFrameIndex = frame;
        observation.availableFrameIndex = frame;
        observation.queryLagFrames = 0;
        observation.preDecisionGpuUs = 100.0;
        observation.runCostUs = runCostUs;
        observation.postReadyTailUs = 1000.0;
        observation.runCostValid = true;
        observation.valid = true;
        snapshot.observations.push_back(observation);
    }
    return snapshot;
}

// ------------------------------ Predictors ------------------------------

void testRollingEmpiricalRiskPredictor() {
    RollingEmpiricalRiskPredictor risk;
    const auto prediction = risk.predict(orderedEight(), 6.5);

    CHECK(prediction.valid);
    CHECK_NEAR(prediction.predictedRunP95Us, 7.65);
    CHECK_NEAR(prediction.predictedRisk, 0.25);
    CHECK(prediction.runObservationCount == 8);
}

void testUnconditionalQ95Predictor() {
    UnconditionalRollingQ95Predictor q95;
    const auto prediction = q95.predict(orderedEight(), 7.65);

    CHECK(prediction.valid);
    CHECK_NEAR(prediction.predictedRunP95Us, 7.65);
    CHECK_NEAR(prediction.predictedRisk, 0.0);
}

void testEwmaPredictor() {
    EwmaCostPredictor ewma;
    const auto prediction = ewma.predict({10, 11, 12, 13, 14, 15, 16, 17}, 14.4);

    CHECK(prediction.valid);
    CHECK_NEAR(prediction.predictedRunP95Us, 14.40045166015625);
    CHECK_NEAR(prediction.predictedRisk, 1.0);
}

void testPredictorRejectsInvalidInput() {
    RollingEmpiricalRiskPredictor risk;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    CHECK(!risk.predict({1, 2, 3}, 10).valid);
    CHECK(!risk.predict({1, 2, 3, 4, 5, 6, 7, nan}, 10).valid);
}

void testConfigurablePredictor() {
    ConfigurablePredictor configured;
    CHECK(std::string(configured.name()) == "rolling_empirical_q95_risk_v1");

    CHECK(configured.setKind("ewma"));
    CHECK(std::string(configured.name()) == "ewma_alpha_0_25_v1");

    CHECK(!configured.setKind("unknown"));
    CHECK(std::string(configured.name()) == "ewma_alpha_0_25_v1");
}

// ------------------------------ Observations ------------------------------

void testIsVisible() {
    const Observation available = makeVisibleObservation(5, 8, 2);
    CHECK(isVisible(available, 8));
    CHECK(!isVisible(available, 6));

    Observation excessiveLag = available;
    excessiveLag.queryLagFrames = 4;
    CHECK(!isVisible(excessiveLag, 8));
}

void testVisibleObservationsAreFilteredAndSorted() {
    const Observation later = makeVisibleObservation(7, 8, 1);
    const Observation earlier = makeVisibleObservation(3, 4, 1);
    Observation invalid = earlier;
    invalid.valid = false;

    Snapshot snapshot;
    snapshot.decisionFrameIndex = 8;
    snapshot.observations = {later, earlier, invalid};

    const auto visible = visibleObservations(snapshot);
    CHECK(visible.size() == 2);
    CHECK(visible[0]->sourceFrameIndex == 3);
    CHECK(visible[1]->sourceFrameIndex == 7);
}

// ------------------------------ Budget and decisions ------------------------------

void testBudgetEstimation() {
    std::vector<Observation> stored;
    for (uint64_t frame = 0; frame < kHistorySize; ++frame) {
        Observation observation;
        observation.sourceFrameIndex = frame;
        observation.availableFrameIndex = frame;
        observation.valid = true;
        observation.preDecisionGpuUs = 100.0 + static_cast<double>(frame);
        observation.postReadyTailUs = 1000.0 * static_cast<double>(frame + 1);
        stored.push_back(observation);
    }

    std::vector<const Observation*> visible;
    for (const auto& observation : stored) {
        visible.push_back(&observation);
    }

    const Budget budget = estimateBudget(visible);
    CHECK(budget.valid);
    CHECK(budget.visibleFrameCount == kHistorySize);
    CHECK_NEAR(budget.expectedPreDecisionUs, 103.5);
    CHECK_NEAR(budget.reserveUs, 7650.0);
    CHECK_NEAR(budget.availableUs, 7913.5);

    const std::vector<const Observation*> tooShort(visible.begin(), visible.end() - 1);
    CHECK(!estimateBudget(tooShort).valid);
}

void testDecisionGuards() {
    RollingEmpiricalRiskPredictor predictor;

    Snapshot snapshot = makeSnapshot();
    Result result = evaluate(snapshot, predictor);
    CHECK(result.budget.valid);
    CHECK(result.prediction.valid);
    CHECK(result.recommendation == "REUSE");
    CHECK(activeRequestsReuse(result));

    snapshot.reuseHistoryAge = snapshot.maxReuseAge;
    result = evaluate(snapshot, predictor);
    CHECK(result.recommendation == "RUN");
    CHECK(result.reason == "forced_run_tmax");
    CHECK(!activeRequestsReuse(result));

    snapshot = makeSnapshot();
    snapshot.reuseInputsValid = false;
    result = evaluate(snapshot, predictor);
    CHECK(result.recommendation == "RUN");
    CHECK(result.reason == "forced_run_reuse_inputs_unavailable");

    snapshot = makeSnapshot();
    snapshot.reuseHistoryValid = false;
    result = evaluate(snapshot, predictor);
    CHECK(result.recommendation == "RUN");
    CHECK(result.reason == "forced_run_history_invalid");
}

// ------------------------------ Spatial tiles and geometry ------------------------------

void testTileIdsFromMask() {
    constexpr uint32_t validMask = makeMask(1, 4, 9, 14);
    TileSet selected{};

    CHECK(tileIdsFromMask(validMask, selected));
    CHECK((selected == TileSet{1, 4, 9, 14}));

    CHECK(!tileIdsFromMask(0x0007u, selected));
    CHECK(!tileIdsFromMask(0x001fu, selected));

    CHECK(tileIdsFromMask(validMask, selected));
}

void testTileGroups() {
    const TileSet selected{1, 4, 9, 14};

    const auto tiles4 = tileGroups(selected, "tiles4");
    CHECK(tiles4.size() == 4);
    CHECK(tiles4[0] == std::vector<uint32_t>{1});
    CHECK(tiles4[3] == std::vector<uint32_t>{14});

    const auto rows2 = tileGroups(selected, "rows2");
    CHECK(rows2.size() == 2);
    CHECK((rows2[0] == std::vector<uint32_t>{1, 4}));
    CHECK((rows2[1] == std::vector<uint32_t>{9, 14}));

    const auto merged = tileGroups(selected, "merged1");
    CHECK(merged.size() == 1);
    CHECK((merged[0] == std::vector<uint32_t>{1, 4, 9, 14}));

    CHECK(tileGroups(selected, "unsupported").empty());
}

void testBoundsAndUnionArea() {
    const std::vector<Rect> rects{{0, 0, 4, 3}, {4, 0, 3, 3}, {2, 2, 4, 3}};

    const auto roi = bounds(rects, {0, 1});
    CHECK(roi.has_value());
    CHECK(roi->x == 0 && roi->y == 0 && roi->width == 7 && roi->height == 3);

    CHECK(!bounds(rects, {}).has_value());
    CHECK(!bounds(rects, {3}).has_value());

    CHECK(unionArea({{0, 0, 4, 3}, {2, 1, 4, 3}}) == 20);
    CHECK(unionArea({}) == 0);
}

void testCrop() {
    const auto cropResult = crop({5, 6, 4, 3}, 12, 10, 2);
    CHECK(cropResult.has_value());
    CHECK(cropResult->rect.x == 3 && cropResult->rect.y == 4);
    CHECK(cropResult->rect.width == 8 && cropResult->rect.height == 6);
    CHECK(cropResult->offsetX == 2 && cropResult->offsetY == 2);

    const auto edgeCrop = crop({0, 0, 2, 2}, 8, 8, 3);
    CHECK(edgeCrop.has_value());
    CHECK(edgeCrop->rect.x == 0 && edgeCrop->rect.y == 0);
    CHECK(edgeCrop->rect.width == 5 && edgeCrop->rect.height == 5);

    CHECK(!crop({7, 7, 2, 2}, 8, 8, 1).has_value());
}

void testSelectTiles() {
    std::array<uint32_t, 16> ages{};

    CHECK((selectTiles("rotating_block", ages, 0) == TileSet{5, 6, 9, 10}));
    CHECK((selectTiles("rotating_block", ages, 1) == TileSet{8, 9, 12, 13}));
    CHECK((selectTiles("soft_refresh_cycle", ages, 3) == TileSet{10, 11, 14, 15}));

    ages[2] = 4;
    ages[3] = 4;
    ages[6] = 4;
    ages[7] = 4;
    CHECK((selectTiles("age_priority_block", ages, 0) == TileSet{2, 3, 6, 7}));
    CHECK((selectTiles("explicit_mask", ages, 99) == TileSet{5, 6, 9, 10}));
}

}

int main() {
    testRollingEmpiricalRiskPredictor();
    testUnconditionalQ95Predictor();
    testEwmaPredictor();
    testPredictorRejectsInvalidInput();
    testConfigurablePredictor();

    testIsVisible();
    testVisibleObservationsAreFilteredAndSorted();

    testBudgetEstimation();
    testDecisionGuards();

    testTileIdsFromMask();
    testTileGroups();
    testBoundsAndUnionArea();
    testCrop();
    testSelectTiles();

    std::cout << gChecks << " checks, " << gFailures << " failures\n";
    return gFailures == 0
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
