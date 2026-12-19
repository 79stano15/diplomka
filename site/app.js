import {
  DICE_COUNT,
  GOAL,
  applyAction,
  chooseModelAction,
  countDice,
  getLegalActions,
  scoreSelection,
  validatePolicyModel,
} from "./dice-game.js";

const $ = (selector) => document.querySelector(selector);
const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));

const elements = {
  fileInput: $("#presentation-file"),
  dropzone: $("#dropzone"),
  preview: $("#presentation-preview"),
  gameShell: $(".game-shell"),
  humanCard: $("#human-card"),
  opponentCard: $("#opponent-card"),
  humanScore: $("#human-score"),
  opponentScore: $("#opponent-score"),
  humanProgress: $("#human-progress"),
  opponentProgress: $("#opponent-progress"),
  humanTurn: $("#human-turn-indicator"),
  opponentTurn: $("#opponent-turn-indicator"),
  round: $("#round-label"),
  turnPoints: $("#turn-points"),
  diceTray: $("#dice-tray"),
  selectionCaption: $("#selection-caption"),
  status: $("#game-status"),
  bankButton: $("#bank-button"),
  rollButton: $("#roll-button"),
  newGameButton: $("#new-game-button"),
  rulesToggle: $("#rules-toggle"),
  rulesPanel: $("#rules-panel"),
};

let policy = null;
let state = null;
let busy = false;
let rollingDice = false;
let diceLanding = false;
let diceValues = [];
let dicePositions = [];
let selectedDice = new Set();
let markedDice = new Set();
let visibleStatus = "Pripravujem herný stôl.";
let rollNumber = 0;
let previewUrl = null;

const numberFormat = new Intl.NumberFormat("sk-SK");

function setStatus(message) {
  visibleStatus = message;
  elements.status.textContent = message;
}

function makeDie(value, index, active, selected) {
  const die = document.createElement("button");
  die.type = "button";
  die.className = `die die-${value}${selected ? " is-selected" : ""}${diceLanding ? " is-landing" : ""}`;
  die.disabled = !active || busy || rollingDice || Boolean(state.winner);
  die.setAttribute("aria-label", `${value} ${value === 1 ? "bodka" : "bodky"}${selected ? ", označená" : ""}`);
  die.setAttribute("aria-pressed", String(selected));
  die.dataset.dieIndex = String(index);
  const position = dicePositions[index] ?? { x: 50, y: 50, startX: 0, startY: 0, rotation: 0 };
  die.style.setProperty("--die-left", `${position.x}%`);
  die.style.setProperty("--die-top", `${position.y}px`);
  die.style.setProperty("--die-start-x", `${position.startX}px`);
  die.style.setProperty("--die-start-y", `${position.startY}px`);
  die.style.setProperty("--die-rotation", `${position.rotation}deg`);
  die.style.setProperty("--fall-delay", `${index * 38}ms`);

  const face = document.createElement("span");
  face.className = "die-face";
  for (let pip = 0; pip < 9; pip += 1) {
    const dot = document.createElement("i");
    dot.className = `pip${pipIsVisible(value, pip) ? " pip-visible" : ""}`;
    face.append(dot);
  }
  die.append(face);
  return die;
}

function makeDiceCupScene() {
  const scene = document.createElement("div");
  scene.className = "cup-scene";
  scene.setAttribute("role", "img");
  scene.setAttribute("aria-label", "Kožený pohár trasie kockami pred hodom");

  const aura = document.createElement("span");
  aura.className = "cup-aura";
  const lift = document.createElement("div");
  lift.className = "cup-lift";
  const shake = document.createElement("div");
  shake.className = "cup-shake";
  const vessel = document.createElement("div");
  vessel.className = "cup-vessel";

  const opening = document.createElement("span");
  opening.className = "cup-opening";
  const band = document.createElement("span");
  band.className = "cup-band";
  for (const mark of ["✧", "◈", "✧"]) {
    const rune = document.createElement("i");
    rune.textContent = mark;
    band.append(rune);
  }
  const emblem = document.createElement("span");
  emblem.className = "cup-emblem";
  emblem.textContent = "Q";

  vessel.append(opening, band, emblem);
  shake.append(vessel);
  lift.append(shake);
  scene.append(aura, lift);
  return scene;
}

function scatterDice(count) {
  const { width, height } = elements.diceTray.getBoundingClientRect();
  const size = Math.min(58, Math.max(40, width / 7));
  const marginX = size * 0.72;
  const marginY = size * 0.65;
  const minDistance = size * 1.08;
  const positions = [];
  let separation = minDistance;

  for (let attempt = 0; attempt < 2_500 && positions.length < count; attempt += 1) {
    const point = {
      x: marginX + Math.random() * Math.max(1, width - marginX * 2),
      y: marginY + Math.random() * Math.max(1, height - marginY * 2),
      rotation: Math.round(Math.random() * 36 - 18),
    };
    if (positions.every((other) => Math.hypot(point.x - other.x, point.y - other.y) >= separation)) {
      positions.push(point);
    }
    if (attempt > 700 && positions.length < count) separation = minDistance * 0.9;
    if (attempt > 1_500 && positions.length < count) separation = minDistance * 0.76;
  }

  while (positions.length < count) {
    const index = positions.length;
    const columns = Math.min(3, count);
    const rows = Math.ceil(count / columns);
    const column = index % columns;
    const row = Math.floor(index / columns);
    positions.push({
      x: width * ((column + 0.5) / columns),
      y: height * ((row + 0.5) / rows),
      rotation: Math.round(Math.random() * 36 - 18),
    });
  }

  return positions.map((point) => ({
    x: (point.x / Math.max(width, 1)) * 100,
    y: point.y,
    startX: width / 2 - point.x,
    startY: height / 2 - point.y,
    rotation: point.rotation,
  }));
}

function pipIsVisible(value, position) {
  const patterns = {
    1: [4],
    2: [0, 8],
    3: [0, 4, 8],
    4: [0, 2, 6, 8],
    5: [0, 2, 4, 6, 8],
    6: [0, 2, 3, 5, 6, 8],
  };
  return patterns[value]?.includes(position) ?? false;
}

function renderDice() {
  elements.diceTray.replaceChildren();
  if (!state) {
    elements.diceTray.classList.add("is-empty");
    return;
  }

  if (rollingDice) {
    elements.diceTray.classList.remove("is-empty");
    elements.diceTray.classList.add("is-cup-roll");
    elements.diceTray.append(makeDiceCupScene());
    return;
  }

  elements.diceTray.classList.remove("is-cup-roll");
  if (!state.roll) {
    elements.diceTray.classList.add("is-empty");
    return;
  }

  elements.diceTray.classList.remove("is-empty");
  const aiTurn = state.player === 1;
  diceValues.forEach((value, index) => {
    const selected = aiTurn ? markedDice.has(index) : selectedDice.has(index);
    elements.diceTray.append(makeDie(value, index, !aiTurn && Boolean(state.roll), selected));
  });
}

function currentSelection() {
  const picked = state?.player === 1 ? markedDice : selectedDice;
  return countDice([...picked].map((index) => diceValues[index]));
}

function updateScores() {
  const humanScore = state?.scores[0] ?? 0;
  const modelScore = state?.scores[1] ?? 0;
  elements.humanScore.textContent = numberFormat.format(humanScore);
  elements.opponentScore.textContent = numberFormat.format(modelScore);
  elements.humanProgress.style.width = `${Math.min(100, humanScore / GOAL * 100)}%`;
  elements.opponentProgress.style.width = `${Math.min(100, modelScore / GOAL * 100)}%`;
  elements.humanCard.classList.toggle("is-active", state?.player === 0 && !state?.winner);
  elements.opponentCard.classList.toggle("is-active", state?.player === 1 && !state?.winner);
  elements.gameShell.classList.toggle("model-turn", state?.player === 1 && !state?.winner);
  elements.humanTurn.classList.toggle("is-visible", state?.player === 0 && !state?.winner);
  elements.opponentTurn.classList.toggle("is-visible", state?.player === 1 && !state?.winner);
  elements.turnPoints.innerHTML = `${numberFormat.format(state?.turnPoints ?? 0)} <small>bodov v banku</small>`;
}

function updateControls() {
  const onHumanRoll = state?.player === 0 && Boolean(state.roll) && !busy && !state.winner;
  const points = scoreSelection(currentSelection());
  const actions = points > 0 ? getLegalActions(state) : [];
  const bankAction = actions.find((action) => action.bank);
  const rollAction = actions.find((action) => !action.bank);
  const wins = points > 0 && state.scores[state.player] + state.turnPoints + points >= GOAL;

  elements.bankButton.disabled = !onHumanRoll || !bankAction;
  elements.rollButton.disabled = !onHumanRoll || !rollAction;
  elements.bankButton.innerHTML = `${wins ? "Zapísať a vyhrať" : "Zapísať body"} <span aria-hidden="true">↗</span>`;
  elements.newGameButton.disabled = !policy || busy;

  if (state?.winner !== null && state?.winner !== undefined) {
    elements.selectionCaption.textContent = state.winner === 0
      ? "Výborne — do cieľa si dorazil ako prvý."
      : "Tentoraz bol model o krok vpredu. Skús ďalší hod.";
    elements.round.textContent = state.winner === 0 ? "VÝHRA" : "KONIEC HRY";
    return;
  }

  if (!state?.roll) {
    elements.selectionCaption.textContent = policy
      ? "Hra sa pripravuje…"
      : "Načítavam natrénovanú policy…";
    return;
  }

  if (state.player === 1) {
    const markedPoints = scoreSelection(currentSelection());
    elements.selectionCaption.textContent = markedDice.size
      ? `MODEL OZNAČIL · ${numberFormat.format(markedPoints)} BODOV`
      : "MODEL PREPOČÍTAVA MOŽNOSTI";
    return;
  }

  const selectionPoints = scoreSelection(currentSelection());
  if (!selectedDice.size) {
    elements.selectionCaption.textContent = "Vyber bodujúce kocky, ktoré chceš odložiť.";
  } else if (selectionPoints) {
    elements.selectionCaption.textContent = `VÝBER · +${numberFormat.format(selectionPoints)} BODOV`;
  } else {
    elements.selectionCaption.textContent = "Táto kombinácia neboduje — uprav svoj výber.";
  }
}

function render() {
  if (!state) return;
  updateScores();
  renderDice();
  updateControls();
  elements.round.textContent = `HOD ${String(rollNumber).padStart(2, "0")}`;
  elements.status.textContent = visibleStatus;
}

function actionForSelection(bank) {
  if (!state?.roll) return null;
  const keep = currentSelection();
  return getLegalActions(state).find((action) => (
    action.bank === bank
    && action.keep.every((amount, index) => amount === keep[index])
  )) ?? null;
}

function diceIndexesFor(keep) {
  const used = Array(DICE_COUNT).fill(0);
  const result = [];
  diceValues.forEach((value, index) => {
    if (used[value - 1] < keep[value - 1]) {
      used[value - 1] += 1;
      result.push(index);
    }
  });
  return result;
}

async function performAction(action, source) {
  busy = true;
  const result = applyAction(state, action);
  const actionPoints = numberFormat.format(action.points);

  if (result === "win") {
    setStatus(source === "model" ? `Model uzavrel hru na ${actionPoints} bodoch.` : `Bankuješ ${actionPoints} bodov a vyhrávaš.`);
    render();
    busy = false;
    render();
    return;
  }

  if (result === "bank") {
    setStatus(source === "model"
      ? `Model zapisuje body a odovzdáva ťah.`
      : `Zapísal si body. Teraz hrá súper.`);
  } else {
    setStatus(source === "model"
      ? `Model pokračuje — odložené kocky mu priniesli ${actionPoints} bodov.`
      : `Odložené kocky priniesli ${actionPoints} bodov. Hádžeš ďalej.`);
  }
  diceValues = [];
  dicePositions = [];
  selectedDice.clear();
  markedDice.clear();
  render();
  await wait(result === "bank" ? 850 : 550);
  if (state.winner === null) await rollForCurrentPlayer();
}

async function resolveFarkle() {
  const losingPlayer = state.player;
  state.turnPoints = 0;
  state.diceAvailable = DICE_COUNT;
  state.player = 1 - state.player;
  state.roll = null;
  diceValues = [];
  selectedDice.clear();
  markedDice.clear();
  setStatus(losingPlayer === 0
    ? "Farkle — bez bodujúcej kocky, body z ťahu prepadli."
    : "Súper hodil bez bodujúcej kocky. Ťah prechádza na teba.");
  render();
  await wait(900);
}

async function rollForCurrentPlayer() {
  if (!state || state.winner !== null || !policy) return;
  busy = true;
  rollingDice = true;
  diceLanding = false;
  diceValues = [];
  dicePositions = [];
  selectedDice.clear();
  markedDice.clear();
  setStatus(state.player === 0 ? "Kocky sa kotúľajú po stole…" : "Súper hádže kockami…");
  render();
  await wait(1_120);

  diceValues = Array.from({ length: state.diceAvailable }, () => 1 + Math.floor(Math.random() * DICE_COUNT));
  state.roll = countDice(diceValues);
  rollingDice = false;
  diceLanding = true;
  dicePositions = scatterDice(diceValues.length);
  rollNumber += 1;
  setStatus("Kocky dopadli na stôl…");
  render();
  await wait(720);
  diceLanding = false;

  if (!getLegalActions(state).length) {
    await resolveFarkle();
    if (state.winner === null) await rollForCurrentPlayer();
    return;
  }

  if (state.player === 1) {
    await playModelTurn();
    return;
  }

  busy = false;
  setStatus("Tvoj hod — označ bodujúce kocky a rozhodni sa.");
  render();
}

async function playModelTurn() {
  busy = true;
  setStatus("Súper zvažuje legálne kombinácie…");
  render();
  await wait(900);

  const action = chooseModelAction(state, policy);
  for (const index of diceIndexesFor(action.keep)) {
    markedDice.add(index);
    setStatus("Model označuje kocky, ktoré si ponechá…");
    render();
    await wait(260);
  }

  setStatus(action.bank
    ? "Model si vybral kocky a zapisuje body."
    : "Model si vybral kocky a riskuje ďalším hodom.");
  render();
  await wait(620);
  await performAction(action, "model");
}

async function startNewGame() {
  if (!policy || busy) return;
  busy = true;
  rollNumber = 0;
  selectedDice.clear();
  markedDice.clear();
  diceValues = [];
  dicePositions = [];
  diceLanding = false;
  state = {
    scores: [0, 0],
    player: Math.random() < 0.5 ? 0 : 1,
    turnPoints: 0,
    diceAvailable: DICE_COUNT,
    roll: null,
    winner: null,
  };
  setStatus(state.player === 0
    ? "Začínaš ty. Veľa šťastia."
    : "Prvý hod patrí súperovi.");
  render();
  await wait(450);
  await rollForCurrentPlayer();
}

function onDieClick(event) {
  const die = event.target.closest("[data-die-index]");
  if (!die || state?.player !== 0 || busy) return;
  const index = Number(die.dataset.dieIndex);
  if (selectedDice.has(index)) selectedDice.delete(index);
  else selectedDice.add(index);
  render();
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} kB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function clearPresentation() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  elements.fileInput.value = "";
  elements.preview.classList.remove("has-file");
  const empty = element("div", "preview-empty");
  empty.append(element("span", "preview-spark", "✳"));
  empty.append(element("strong", "", "Tvoj náhľad sa objaví tu"));
  empty.append(element("span", "", "Vyber PDF pre náhľad v stránke alebo PPTX pre informácie o súbore."));
  elements.preview.replaceChildren(empty);
}

function showFileError(message) {
  const notice = element("div", "file-error");
  notice.append(element("strong", "", "Tento formát nepodporujeme."));
  notice.append(element("span", "", message));
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  elements.fileInput.value = "";
  elements.preview.replaceChildren(notice);
}

function showPresentation(file) {
  const extension = file.name.split(".").pop()?.toLowerCase();
  if (!["pdf", "pptx"].includes(extension)) {
    showFileError("Použi súbor PDF alebo PowerPoint .pptx.");
    return;
  }

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  elements.preview.classList.add("has-file");

  const header = element("div", "preview-file-header");
  const identity = element("div", "file-identity");
  identity.append(element("span", `file-type-icon file-type-${extension}`, extension.toUpperCase()));
  const fileCopy = element("div", "file-copy");
  fileCopy.append(element("strong", "", file.name));
  fileCopy.append(element("span", "", `${formatBytes(file.size)} · ${new Date(file.lastModified).toLocaleDateString("sk-SK")}`));
  identity.append(fileCopy);
  const remove = element("button", "remove-file", "Odobrať");
  remove.type = "button";
  remove.addEventListener("click", clearPresentation);
  header.append(identity, remove);

  const content = element("div", "preview-content");
  if (extension === "pdf") {
    const frame = document.createElement("iframe");
    frame.src = previewUrl;
    frame.title = `Lokálny náhľad dokumentu ${file.name}`;
    frame.className = "pdf-frame";
    content.append(frame);
  } else {
    const ppt = element("div", "pptx-preview");
    ppt.append(element("span", "pptx-symbol", "P"));
    ppt.append(element("strong", "", "Prezentácia je pripravená"));
    ppt.append(element("span", "", "Súbor .pptx je načítaný lokálne. Náhľad snímok v prehliadači nie je podporovaný."));
    content.append(ppt);
  }

  const footer = element("div", "preview-status");
  footer.append(element("span", "status-check", "✓"));
  footer.append(element("span", "", "Pripravené · súbor zostáva iba v tejto karte"));
  elements.preview.replaceChildren(header, content, footer);
}

async function loadPolicy() {
  try {
    const response = await fetch("./medium-policy.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    policy = validatePolicyModel(await response.json());
    elements.newGameButton.disabled = false;
    $(".model-badge").classList.add("is-ready");
    $(".model-badge b").textContent = "MODEL PRIPRAVENÝ";
    $(".model-badge small").textContent = "medium · 10 000 tréningových hier";
    setStatus("Natrénovaný model je pripravený. Začni novú hru.");
    elements.selectionCaption.textContent = "Spusti hru a vyber si prvé kocky.";
    render();
  } catch (error) {
    policy = null;
    $(".model-badge").classList.add("is-error");
    $(".model-badge b").textContent = "MODEL SA NENAČÍTAL";
    $(".model-badge small").textContent = "Súbor policy nie je dostupný";
    setStatus(`Natrénovanú policy sa nepodarilo načítať (${error.message}). Otvor stránku cez GitHub Pages alebo lokálny web server.`);
    elements.selectionCaption.textContent = "Hra potrebuje súbor medium-policy.json.";
    elements.newGameButton.disabled = true;
  }
}

elements.diceTray.addEventListener("click", onDieClick);
elements.bankButton.addEventListener("click", () => {
  const action = actionForSelection(true);
  if (action) void performAction(action, "human");
});
elements.rollButton.addEventListener("click", () => {
  const action = actionForSelection(false);
  if (action) void performAction(action, "human");
});
elements.newGameButton.addEventListener("click", () => void startNewGame());
elements.rulesToggle.addEventListener("click", () => {
  const expanded = elements.rulesToggle.getAttribute("aria-expanded") === "true";
  elements.rulesToggle.setAttribute("aria-expanded", String(!expanded));
  elements.rulesPanel.hidden = expanded;
});

elements.fileInput.addEventListener("change", () => {
  if (elements.fileInput.files?.[0]) showPresentation(elements.fileInput.files[0]);
});
elements.dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  elements.dropzone.classList.add("is-dragging");
});
elements.dropzone.addEventListener("dragleave", () => elements.dropzone.classList.remove("is-dragging"));
elements.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropzone.classList.remove("is-dragging");
  const file = event.dataTransfer?.files?.[0];
  if (file) showPresentation(file);
});
window.addEventListener("beforeunload", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});

setStatus(visibleStatus);
void loadPolicy();
