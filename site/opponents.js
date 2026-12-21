export const OPPONENTS = [
  {
    id: "compact-classical",
    name: "Klasická",
    modelPath: "./models/compact-classical.json",
    avatar: "♙",
    avatarClass: "avatar-copper",
    disclosure: "Kompaktná klasická policy, seed 42, checkpoint po 10 000 hrách. V experimente compact_main_01 dosiahla 46,6 % proti v2 v 1 000 zápasoch. Výsledok patrí tomuto experimentálnemu behu.",
  },
  {
    id: "medium",
    name: "Medium",
    modelPath: "./medium-policy.json",
    avatar: "♟",
    avatarClass: "avatar-teal",
    disclosure: "Policy medium, seed 42, checkpoint po 10 000 epizódach. Benchmark 51,93 % ± 1,38 p. b. proti policy v2 je priemerom troch seedov, nie garanciou konkrétneho checkpointu. Kvantový variant beží v klasickej simulácii, nie na kvantovom hardvéri.",
  },
  {
    id: "quantum",
    name: "Kvantová",
    modelPath: "./models/quantum.json",
    avatar: "◈",
    avatarClass: "avatar-violet",
    disclosure: "Kvantová policy compact_quantum, seed 42, checkpoint po 10 000 hrách. Jej 4-kubitový obvod sa presne simuluje statevectorom v prehliadači; nepoužíva kvantový hardvér. V experimente compact_main_01 dosiahla 52,2 % proti v2 v 1 000 zápasoch.",
  },
];
