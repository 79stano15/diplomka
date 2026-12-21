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
import { OPPONENTS } from "../site/opponents.js";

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

test("keeps turn points across consecutive hot-dice rolls", () => {
  const state = {
    scores: [0, 0],
    player: 0,
    turnPoints: 250,
    diceAvailable: 6,
    roll: countDice([1, 2, 3, 4, 5, 6]),
    winner: null,
  };
  const straight = countDice([1, 2, 3, 4, 5, 6]);
  const action = { keep: straight, points: 1_500, bank: false };

  assert.equal(applyAction(state, action), "continue");
  assert.equal(state.turnPoints, 1_750);
  assert.equal(state.diceAvailable, 6);

  state.roll = countDice([1, 2, 3, 4, 5, 6]);
  assert.equal(applyAction(state, action), "continue");
  assert.equal(state.turnPoints, 3_250);
  assert.deepEqual(state.scores, [0, 0]);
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

test("loads every selectable trained opponent checkpoint", async () => {
  assert.deepEqual(OPPONENTS.map((opponent) => opponent.id), [
    "compact-classical",
    "medium",
    "quantum",
  ]);
  assert.deepEqual(OPPONENTS.map((opponent) => opponent.name), [
    "Klasická",
    "Medium",
    "Kvantová",
  ]);

  for (const opponent of OPPONENTS) {
    const modelPath = opponent.modelPath.slice(2);
    const model = JSON.parse(
      await readFile(new URL(`../site/${modelPath}`, import.meta.url), "utf8"),
    );
    validatePolicyModel(model);
    if (model.layers) {
      assert.equal(model.layers[0].weights[0].length, 22, opponent.id);
      assert.equal(model.layers.at(-1).weights.length, 1, opponent.id);
    } else {
      assert.equal(model.encoder.weights[0].length, 22, opponent.id);
      assert.equal(model.readoutLayers.at(-1).weights.length, 1, opponent.id);
    }
    assert.equal(model.name, opponent.id, opponent.id);

    const state = {
      scores: [1_000, 700],
      player: 0,
      turnPoints: 250,
      diceAvailable: 6,
      roll: countDice([1, 2, 3, 4, 5, 6]),
    };
    const action = chooseModelAction(state, model);
    assert.ok(getLegalActions(state).some((legal) => (
      legal.bank === action.bank
      && legal.points === action.points
      && legal.keep.every((amount, index) => amount === action.keep[index])
    )), opponent.id);
  }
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
