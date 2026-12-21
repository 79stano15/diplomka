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

function isDenseLayer(layer, inputWidth, outputWidth) {
  return Array.isArray(layer?.weights)
    && layer.weights.length === outputWidth
    && layer.weights.every((row) => (
      Array.isArray(row)
      && row.length === inputWidth
      && row.every(Number.isFinite)
    ))
    && Array.isArray(layer.bias)
    && layer.bias.length === outputWidth
    && layer.bias.every(Number.isFinite);
}

function hasFiniteShape(value, shape) {
  if (!shape.length) return Number.isFinite(value);
  return Array.isArray(value)
    && value.length === shape[0]
    && value.every((item) => hasFiniteShape(item, shape.slice(1)));
}

export function validatePolicyModel(model) {
  if (model?.kind === "compact_classical") {
    const valid = isDenseLayer(model.encoder, 22, 8)
      && isDenseLayer(model.projection, 8, 4)
      && Array.isArray(model.blockLayers)
      && model.blockLayers.length === 2
      && isDenseLayer(model.blockLayers[0], 4, 4)
      && isDenseLayer(model.blockLayers[1], 4, 4)
      && Array.isArray(model.readoutLayers)
      && model.readoutLayers.length === 2
      && isDenseLayer(model.readoutLayers[0], 16, 8)
      && isDenseLayer(model.readoutLayers[1], 8, 1);
    if (!valid) throw new Error("The compact classical opponent model is malformed.");
    return model;
  }

  if (model?.kind === "compact_quantum") {
    const valid = model.qubits === 4
      && model.depth === 2
      && model.entangle === true
      && isDenseLayer(model.encoder, 22, 8)
      && isDenseLayer(model.projection, 8, 4)
      && hasFiniteShape(model.circuitWeights, [2, 4, 3])
      && Array.isArray(model.readoutLayers)
      && model.readoutLayers.length === 2
      && isDenseLayer(model.readoutLayers[0], 16, 8)
      && isDenseLayer(model.readoutLayers[1], 8, 1);
    if (!valid) throw new Error("The compact quantum opponent model is malformed.");
    return model;
  }

  if (!model || !Array.isArray(model.layers) || model.layers.length !== 3) {
    throw new Error("The trained opponent model is missing or malformed.");
  }

  let inputWidth = 22;
  model.layers.forEach((layer, index) => {
    const outputWidth = Array.isArray(layer.weights) ? layer.weights.length : 0;
    if (!isDenseLayer(layer, inputWidth, outputWidth)
      || outputWidth < 1
      || (index === model.layers.length - 1 && outputWidth !== 1)) {
      throw new Error("The trained opponent model has invalid layer weights.");
    }
    inputWidth = outputWidth;
  });
  return model;
}

function evaluateDense(layer, values, activation = false) {
  return layer.weights.map((row, outputIndex) => {
    const result = row.reduce(
      (sum, weight, inputIndex) => sum + weight * values[inputIndex],
      layer.bias[outputIndex],
    );
    return activation ? Math.tanh(result) : result;
  });
}

function evaluateClassicalCompactPolicy(model, features) {
  const encoded = evaluateDense(model.encoder, features, true);
  const blockInput = evaluateDense(model.projection, encoded, true);
  let local = evaluateDense(model.blockLayers[0], blockInput, true);
  local = evaluateDense(model.blockLayers[1], local, true);
  const correlations = local.map((value, index) => value * local[(index + 1) % 4]);
  const readoutInput = [...encoded, ...local, ...correlations];
  const hidden = evaluateDense(model.readoutLayers[0], readoutInput, true);
  return evaluateDense(model.readoutLayers[1], hidden)[0];
}

function applyRotationY(real, imaginary, wire, angle) {
  const stride = 1 << (3 - wire);
  const cosine = Math.cos(angle / 2);
  const sine = Math.sin(angle / 2);
  for (let base = 0; base < 16; base += stride * 2) {
    for (let offset = 0; offset < stride; offset += 1) {
      const zero = base + offset;
      const one = zero + stride;
      const zeroReal = real[zero];
      const zeroImaginary = imaginary[zero];
      const oneReal = real[one];
      const oneImaginary = imaginary[one];
      real[zero] = cosine * zeroReal - sine * oneReal;
      imaginary[zero] = cosine * zeroImaginary - sine * oneImaginary;
      real[one] = sine * zeroReal + cosine * oneReal;
      imaginary[one] = sine * zeroImaginary + cosine * oneImaginary;
    }
  }
}

function applyRotationZ(real, imaginary, wire, angle) {
  const mask = 1 << (3 - wire);
  const cosine = Math.cos(angle / 2);
  const sine = Math.sin(angle / 2);
  for (let basis = 0; basis < 16; basis += 1) {
    const phaseSine = (basis & mask) === 0 ? -sine : sine;
    const basisReal = real[basis];
    const basisImaginary = imaginary[basis];
    real[basis] = cosine * basisReal - phaseSine * basisImaginary;
    imaginary[basis] = phaseSine * basisReal + cosine * basisImaginary;
  }
}

function applyRotationX(real, imaginary, wire, angle) {
  const stride = 1 << (3 - wire);
  const cosine = Math.cos(angle / 2);
  const sine = Math.sin(angle / 2);
  for (let base = 0; base < 16; base += stride * 2) {
    for (let offset = 0; offset < stride; offset += 1) {
      const zero = base + offset;
      const one = zero + stride;
      const zeroReal = real[zero];
      const zeroImaginary = imaginary[zero];
      const oneReal = real[one];
      const oneImaginary = imaginary[one];
      real[zero] = cosine * zeroReal + sine * oneImaginary;
      imaginary[zero] = cosine * zeroImaginary - sine * oneReal;
      real[one] = cosine * oneReal + sine * zeroImaginary;
      imaginary[one] = cosine * oneImaginary - sine * zeroReal;
    }
  }
}

function applyCnotRing(real, imaginary) {
  for (let wire = 0; wire < 4; wire += 1) {
    const control = 1 << (3 - wire);
    const targetWire = (wire + 1) % 4;
    const target = 1 << (3 - targetWire);
    const nextReal = new Float64Array(16);
    const nextImaginary = new Float64Array(16);
    for (let basis = 0; basis < 16; basis += 1) {
      const destination = (basis & control) === 0 ? basis : basis ^ target;
      nextReal[destination] = real[basis];
      nextImaginary[destination] = imaginary[basis];
    }
    real.set(nextReal);
    imaginary.set(nextImaginary);
  }
}

function evaluateQuantumCorrelations(inputs, model) {
  const real = new Float64Array(16);
  const imaginary = new Float64Array(16);
  real[0] = 1;

  for (let layer = 0; layer < model.depth; layer += 1) {
    for (let wire = 0; wire < model.qubits; wire += 1) {
      const weights = model.circuitWeights[layer][wire];
      applyRotationY(real, imaginary, wire, Math.PI * inputs[wire] + weights[0]);
      applyRotationZ(real, imaginary, wire, weights[1]);
    }

    if (model.entangle) applyCnotRing(real, imaginary);

    for (let wire = 0; wire < model.qubits; wire += 1) {
      applyRotationX(real, imaginary, wire, model.circuitWeights[layer][wire][2]);
    }
  }

  const local = Array(4).fill(0);
  const correlations = Array(4).fill(0);
  for (let basis = 0; basis < 16; basis += 1) {
    const probability = real[basis] ** 2 + imaginary[basis] ** 2;
    const signs = Array.from({ length: 4 }, (_, wire) => (
      (basis & (1 << (3 - wire))) === 0 ? 1 : -1
    ));
    for (let wire = 0; wire < 4; wire += 1) {
      local[wire] += probability * signs[wire];
      correlations[wire] += probability * signs[wire] * signs[(wire + 1) % 4];
    }
  }
  return [...local, ...correlations];
}

function evaluateQuantumPolicy(model, features) {
  const encoded = evaluateDense(model.encoder, features, true);
  const blockInput = evaluateDense(model.projection, encoded, true);
  const quantumFeatures = evaluateQuantumCorrelations(blockInput, model);
  const hidden = evaluateDense(model.readoutLayers[0], [...encoded, ...quantumFeatures], true);
  return evaluateDense(model.readoutLayers[1], hidden)[0];
}

function evaluatePolicy(model, features) {
  if (model.kind === "compact_classical") {
    return evaluateClassicalCompactPolicy(model, features);
  }
  if (model.kind === "compact_quantum") {
    return evaluateQuantumPolicy(model, features);
  }
  let values = features;
  model.layers.forEach((layer, index) => {
    values = evaluateDense(layer, values, index < model.layers.length - 1);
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
