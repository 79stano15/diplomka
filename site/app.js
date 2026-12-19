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
import { OPPONENTS } from "./opponents.js";

const $ = (selector) => document.querySelector(selector);
const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));

const elements = {
  fileInput: $("#presentation-file"),
  dropzone: $("#dropzone"),
  preview: $("#presentation-preview"),
  gameLobby: $("#model-lobby"),
  opponentGrid: $("#opponent-grid"),
  selectedOpponentSummary: $("#selected-opponent-summary"),
  opponentLoadStatus: $("#opponent-load-status"),
  startGameButton: $("#start-game-button"),
  gameShell: $("#game-shell"),
  changeOpponentButton: $("#change-opponent-button"),
  opponentName: $("#opponent-name"),
  opponentAvatar: $("#opponent-avatar"),
  modelDisclosure: $("#model-disclosure"),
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
let selectedOpponent = OPPONENTS[0];
const policyCache = new Map();
let selectionVersion = 0;
let state = null;
let busy = false;
let rollingDice = false;
let diceLanding = false;
let showingFarkle = false;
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
  const radius = Math.min(width * 0.3, height * 0.34);
  const radiusX = Math.min(radius, Math.max(0, width / 2 - size * 0.8));
  const radiusY = Math.min(radius, Math.max(0, height / 2 - size * 0.8));
  const angleOffset = Math.random() * Math.PI * 2;
  const positions = Array.from({ length: count }, (_, index) => {
    const angle = angleOffset + (Math.PI * 2 * index) / count + (Math.random() - 0.5) * 0.22;
    const distance = 0.82 + Math.random() * 0.22;
    return {
      x: width / 2 + Math.cos(angle) * radiusX * distance,
      y: height / 2 + Math.sin(angle) * radiusY * distance,
      rotation: Math.round(Math.random() * 54 - 27),
    };
  });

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
  elements.changeOpponentButton.disabled = busy;

  if (showingFarkle) {
    elements.selectionCaption.textContent = "SMOLA · BEZ BODUJÚCEJ KOMBINÁCIE";
    return;
  }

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
  showingFarkle = true;
  selectedDice.clear();
  markedDice.clear();
  setStatus(losingPlayer === 0
    ? "SMOLA! Nenašiel si bodujúcu kocku — body z ťahu prepadli."
    : "SMOLA! Súper nenašiel bodujúcu kombináciu.");
  render();
  await wait(3_100);
  state.diceAvailable = DICE_COUNT;
  state.player = 1 - losingPlayer;
  state.roll = null;
  diceValues = [];
  dicePositions = [];
  showingFarkle = false;
  render();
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
  await wait(3_100);

  const action = chooseModelAction(state, policy);
  for (const index of diceIndexesFor(action.keep)) {
    markedDice.add(index);
    setStatus("Model označuje kocky, ktoré si ponechá…");
    render();
    await wait(1_050);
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
  elements.gameLobby.hidden = true;
  elements.gameShell.hidden = false;
  elements.opponentName.textContent = selectedOpponent.name;
  elements.opponentAvatar.textContent = selectedOpponent.avatar;
  elements.opponentAvatar.className = `avatar avatar-model ${selectedOpponent.avatarClass}`;
  elements.modelDisclosure.textContent = selectedOpponent.id === "medium"
    ? "Policy medium (seed 42), checkpoint po 10 000 epizódach. Variant dosiahol priemerne 51,93 % ± 1,38 p. b. proti referenčnej policy v2 v benchmarku cez tri seedy a 1 000 zápasov na checkpoint; nejde o garanciu konkrétneho zápasu. Kvantový variant výskumu sa tu nespúšťa."
    : `${selectedOpponent.description} Checkpoint: ${selectedOpponent.modelPath.replace("./", "")}. Samostatný benchmark úspešnosti tohto checkpointu nie je v README uvedený. Kvantový variant výskumu sa tu nespúšťa.`;
  busy = true;
  rollNumber = 0;
  showingFarkle = false;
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

function returnToLobby() {
  if (busy) return;
  state = null;
  diceValues = [];
  dicePositions = [];
  selectedDice.clear();
  markedDice.clear();
  rollingDice = false;
  diceLanding = false;
  showingFarkle = false;
  elements.gameShell.hidden = true;
  elements.gameLobby.hidden = false;
  elements.opponentLoadStatus.textContent = "Vybraný model je pripravený na hru.";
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

const opponentButtons = new Map();

function createOpponentCard(opponent) {
  const button = element("button", "opponent-option");
  button.type = "button";
  button.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-label", `Vybrať model ${opponent.name}`);
  button.addEventListener("click", () => void selectOpponentModel(opponent.id));

  const heading = element("span", "opponent-option-heading");
  heading.append(element("span", `avatar opponent-option-avatar ${opponent.avatarClass}`, opponent.avatar));
  const identity = element("span", "opponent-option-identity");
  identity.append(element("strong", "", opponent.name));
  identity.append(element("span", "", opponent.title));
  heading.append(identity, element("span", "opponent-option-check", "✓"));

  button.append(heading);
  button.append(element("span", "opponent-option-description", opponent.description));
  button.append(element("span", "opponent-option-architecture", `POLICY · ${opponent.architecture}`));
  return button;
}

function updateOpponentOptions() {
  for (const opponent of OPPONENTS) {
    opponentButtons.get(opponent.id)?.setAttribute(
      "aria-pressed",
      String(opponent.id === selectedOpponent.id),
    );
  }

  const avatar = element(
    "span",
    `avatar selected-opponent-avatar ${selectedOpponent.avatarClass}`,
    selectedOpponent.avatar,
  );
  const copy = element("span", "selected-opponent-copy");
  copy.append(element("small", "", "VYBRANÝ SÚPER"));
  copy.append(element("strong", "", selectedOpponent.name));
  copy.append(element("span", "", selectedOpponent.title));
  elements.selectedOpponentSummary.replaceChildren(avatar, copy);

  elements.startGameButton.replaceChildren(
    document.createTextNode("Sadnúť za stôl "),
    element("span", "", "↗"),
  );
  elements.startGameButton.disabled = !policy || busy;
}

async function selectOpponentModel(opponentId) {
  const opponent = OPPONENTS.find((candidate) => candidate.id === opponentId);
  if (!opponent || busy) return;

  selectedOpponent = opponent;
  const requestVersion = ++selectionVersion;
  policy = policyCache.get(opponent.id) ?? null;
  elements.opponentLoadStatus.textContent = policy
    ? "Vybraný model je pripravený na hru."
    : `Načítavam ${opponent.name}…`;
  updateOpponentOptions();
  if (policy) return;

  try {
    const response = await fetch(opponent.modelPath);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const loadedPolicy = validatePolicyModel(await response.json());
    policyCache.set(opponent.id, loadedPolicy);
    if (requestVersion !== selectionVersion) return;
    policy = loadedPolicy;
    elements.opponentLoadStatus.textContent = "Vybraný model je pripravený na hru.";
    updateOpponentOptions();
  } catch (error) {
    if (requestVersion !== selectionVersion) return;
    policy = null;
    elements.opponentLoadStatus.textContent = `Model sa nepodarilo načítať (${error.message}). Skús inú policy alebo otvor stránku cez web server.`;
    updateOpponentOptions();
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
elements.startGameButton.addEventListener("click", () => void startNewGame());
elements.changeOpponentButton.addEventListener("click", returnToLobby);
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
for (const opponent of OPPONENTS) {
  const button = createOpponentCard(opponent);
  opponentButtons.set(opponent.id, button);
  elements.opponentGrid.append(button);
}
updateOpponentOptions();
void selectOpponentModel(selectedOpponent.id);
