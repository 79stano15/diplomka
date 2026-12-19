import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  actionFeatures,
  applyAction,
  chooseModelAction,
  countDice,
  getLegalActions,
  scoreSelection,
  validatePolicyModel,
} from "../site/dice-game.js";

const trainedModel = JSON.parse(
  await readFile(new URL("../site/medium-policy.json", import.meta.url), "utf8"),
);

test("scores the project's singles, triples, straights and multipliers", () => {
  assert.equal(scoreSelection([1, 0, 0, 0, 0, 0]), 100);
  assert.equal(scoreSelection([0, 0, 0, 0, 2, 0]), 100);
  assert.equal(scoreSelection([3, 0, 0, 0, 0, 0]), 1_000);
  assert.equal(scoreSelection([4, 0, 0, 0, 0, 0]), 2_000);
  assert.equal(scoreSelection([0, 0, 0, 0, 0, 3]), 600);
  assert.equal(scoreSelection([1, 1, 1, 1, 1, 1]), 1_500);
  assert.equal(scoreSelection([0, 1, 1, 1, 1, 1]), 750);
  assert.equal(scoreSelection([1, 0, 0, 0, 1, 0]), 150);
});

test("rejects selections that include a non-scoring die", () => {
  assert.equal(scoreSelection([1, 1, 0, 0, 0, 0]), 0);
  assert.equal(scoreSelection([0, 1, 0, 0, 1, 0]), 0);
});

test("recognizes a farkle roll with no legal scoring subset", () => {
  const state = {
    scores: [0, 0],
    player: 0,
    turnPoints: 300,
    diceAvailable: 6,
    roll: countDice([2, 3, 4, 6, 6, 2]),
  };
  assert.deepEqual(getLegalActions(state), []);
});

test("enumerates only legal subsets and forces a winning bank", () => {
  const state = {
    scores: [3_900, 0],
    player: 0,
    turnPoints: 0,
    diceAvailable: 2,
    roll: [1, 0, 0, 0, 1, 0],
  };
  const actions = getLegalActions(state);
  assert.deepEqual(actions, [
    { keep: [0, 0, 0, 0, 1, 0], points: 50, bank: true },
    { keep: [0, 0, 0, 0, 1, 0], points: 50, bank: false },
    { keep: [1, 0, 0, 0, 0, 0], points: 100, bank: true },
    { keep: [1, 0, 0, 0, 1, 0], points: 150, bank: true },
  ]);
});

test("refreshes all six dice after a full clear and banks accumulated points", () => {
  const state = {
    scores: [500, 300],
    player: 0,
    turnPoints: 200,
    diceAvailable: 2,
    roll: [1, 0, 0, 0, 1, 0],
    winner: null,
  };

  assert.equal(applyAction(state, {
    keep: [1, 0, 0, 0, 1, 0],
    points: 150,
    bank: false,
  }), "continue");
  assert.equal(state.diceAvailable, 6);
  assert.equal(state.turnPoints, 350);
  assert.equal(state.roll, null);

  state.roll = [1, 0, 0, 0, 0, 0];
  assert.equal(applyAction(state, {
    keep: [1, 0, 0, 0, 0, 0],
    points: 100,
    bank: true,
  }), "bank");
  assert.deepEqual(state.scores, [950, 300]);
  assert.equal(state.turnPoints, 0);
  assert.equal(state.diceAvailable, 6);
  assert.equal(state.player, 1);
});

test("matches the training feature shape and chooses a model-scored legal action", () => {
  const state = {
    scores: [1_000, 700],
    player: 0,
    turnPoints: 250,
    diceAvailable: 3,
    roll: countDice([1, 2, 5]),
  };
  const actions = getLegalActions(state);
  const features = actionFeatures(state, actions[0]);

  assert.equal(features.length, 22);
  assert.equal(features[0], 0.25);
  assert.equal(features[9], Number(actions[0].bank));
  assert.equal(validatePolicyModel(trainedModel), trainedModel);
  assert.deepEqual(chooseModelAction(state, trainedModel), {
    keep: [1, 0, 0, 0, 1, 0],
    points: 150,
    bank: true,
  });
});

test("awards the final score and declares the winner at the target", () => {
  const state = {
    scores: [3_900, 2_000],
    player: 0,
    turnPoints: 0,
    diceAvailable: 1,
    roll: [1, 0, 0, 0, 0, 0],
    winner: null,
  };

  assert.equal(applyAction(state, {
    keep: [1, 0, 0, 0, 0, 0],
    points: 100,
    bank: true,
  }), "win");
  assert.equal(state.scores[0], 4_000);
  assert.equal(state.winner, 0);
});
