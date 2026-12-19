export const GOAL = 4_000;
export const DICE_COUNT = 6;

const FULL_STRAIGHT = [1, 1, 1, 1, 1, 1];
const SMALL_STRAIGHT = [0, 1, 1, 1, 1, 1];

export function countDice(values) {
  const counts = Array(DICE_COUNT).fill(0);

  for (const value of values) {
    if (!Number.isInteger(value) || value < 1 || value > DICE_COUNT) {
      throw new RangeError(`Invalid die value: ${value}`);
    }
    counts[value - 1] += 1;
  }

  return counts;
}

export function scoreSelection(keep) {
  if (!Array.isArray(keep) || keep.length !== DICE_COUNT
    || keep.some((amount) => !Number.isInteger(amount) || amount < 0)) {
    return 0;
  }

  if (keep.every((amount, index) => amount === FULL_STRAIGHT[index])) {
    return 1_500;
  }
  if (keep.every((amount, index) => amount === SMALL_STRAIGHT[index])) {
    return 750;
  }

  let points = 0;
  for (let index = 0; index < DICE_COUNT; index += 1) {
    const amount = keep[index];
    if (amount === 0) continue;

    const face = index + 1;
    if (amount >= 3) {
      const base = face === 1 ? 1_000 : 100 * face;
      points += base * (2 ** (amount - 3));
    } else if (face === 1) {
      points += 100 * amount;
    } else if (face === 5) {
      points += 50 * amount;
    } else {
      return 0;
    }
  }

  return points;
}

function allSubmultisets(roll) {
  const result = [];
  const current = Array(DICE_COUNT).fill(0);

  function generate(index) {
    if (index === DICE_COUNT) {
      if (current.some(Boolean)) result.push([...current]);
      return;
    }

    for (let amount = 0; amount <= roll[index]; amount += 1) {
      current[index] = amount;
      generate(index + 1);
    }
  }

  generate(0);
  return result;
}

export function getLegalActions(state, goal = GOAL) {
  if (!state.roll) return [];

  const actions = [];
  for (const keep of allSubmultisets(state.roll)) {
    const points = scoreSelection(keep);
    if (!points) continue;

    const wins = state.scores[state.player] + state.turnPoints + points >= goal;
    actions.push({ keep, points, bank: true });
    if (!wins) actions.push({ keep, points, bank: false });
  }
  return actions;
}

export function actionFeatures(state, action, goal = GOAL) {
  if (!state.roll) throw new Error("Cannot score an action without a roll.");

  const kept = action.keep.reduce((sum, amount) => sum + amount, 0);
  const remaining = state.diceAvailable - kept;
  const nextDice = remaining === 0 ? DICE_COUNT : remaining;

  return [
    state.scores[state.player] / goal,
    state.scores[1 - state.player] / goal,
    (state.scores[state.player] - state.scores[1 - state.player]) / goal,
    state.turnPoints / goal,
    state.diceAvailable / DICE_COUNT,
    action.points / goal,
    (state.turnPoints + action.points) / goal,
    kept / DICE_COUNT,
    nextDice / DICE_COUNT,
    Number(action.bank),
    ...state.roll.map((amount) => amount / DICE_COUNT),
    ...action.keep.map((amount) => amount / DICE_COUNT),
  ];
}

export function validatePolicyModel(model) {
  if (!model || !Array.isArray(model.layers) || model.layers.length !== 3) {
    throw new Error("The trained opponent model is missing or malformed.");
  }

  let inputWidth = 22;
  model.layers.forEach((layer, index) => {
    const outputWidth = Array.isArray(layer.weights) ? layer.weights.length : 0;
    if (!Array.isArray(layer.weights)
      || layer.weights.some((row) => !Array.isArray(row) || row.length !== inputWidth)
      || !Array.isArray(layer.bias) || layer.bias.length !== outputWidth
      || outputWidth < 1
      || (index === model.layers.length - 1 && outputWidth !== 1)
      || [...layer.weights.flat(), ...layer.bias].some((value) => !Number.isFinite(value))) {
      throw new Error("The trained opponent model has invalid layer weights.");
    }
    inputWidth = outputWidth;
  });
  return model;
}

function evaluatePolicy(model, features) {
  let values = features;

  model.layers.forEach((layer, index) => {
    values = layer.weights.map((row, outputIndex) => {
      const value = row.reduce(
        (sum, weight, inputIndex) => sum + weight * values[inputIndex],
        layer.bias[outputIndex],
      );
      return index < model.layers.length - 1 ? Math.tanh(value) : value;
    });
  });

  return values[0];
}

export function chooseModelAction(state, model) {
  const actions = getLegalActions(state);
  if (!actions.length) throw new Error("There are no legal actions to choose.");
  validatePolicyModel(model);

  let bestAction = actions[0];
  let bestScore = -Infinity;
  for (const action of actions) {
    const score = evaluatePolicy(model, actionFeatures(state, action));
    if (score > bestScore) {
      bestAction = action;
      bestScore = score;
    }
  }
  return bestAction;
}

export function applyAction(state, action, goal = GOAL) {
  state.turnPoints += action.points;
  if (state.scores[state.player] + state.turnPoints >= goal) {
    state.scores[state.player] += state.turnPoints;
    state.winner = state.player;
    state.roll = null;
    return "win";
  }

  if (action.bank) {
    state.scores[state.player] += state.turnPoints;
    state.turnPoints = 0;
    state.diceAvailable = DICE_COUNT;
    state.player = 1 - state.player;
    state.roll = null;
    return "bank";
  }

  const remaining = state.diceAvailable
    - action.keep.reduce((sum, amount) => sum + amount, 0);
  state.diceAvailable = remaining === 0 ? DICE_COUNT : remaining;
  state.roll = null;
  return "continue";
}
