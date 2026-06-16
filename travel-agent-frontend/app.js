const fallbackGroups = [
  {
    group_id: "G-0001",
    origin_city: "Moscow",
    destination: "IST",
    budget_rub: 180000,
    group_comment: "Семья с ребёнком, без ночных прилётов",
  },
  {
    group_id: "G-0002",
    origin_city: "St Petersburg",
    destination: "DXB",
    budget_rub: 220000,
    group_comment: "Пара, пляжный отдых, желательно без лишних пересадок",
  },
  {
    group_id: "G-0003",
    origin_city: "Moscow",
    destination: "BKK",
    budget_rub: 260000,
    group_comment: "Один путешественник, нужен багаж и комфортный график",
  },
  {
    group_id: "G-0004",
    origin_city: "Moscow",
    destination: "AYT",
    budget_rub: 140000,
    group_comment: "Бюджетная поездка, можно пакетный тур",
  },
  {
    group_id: "G-0005",
    origin_city: "Moscow",
    destination: "BCN",
    budget_rub: 200000,
    group_comment: "Конфликтующие требования: только прямой рейс и только 5*",
  },
  {
    group_id: "G-0006",
    origin_city: "Moscow",
    destination: "HKT",
    budget_rub: 300000,
    group_comment: "Есть ребёнок и возможное визовое ограничение",
  },
];

const fallbackProfiles = [
  {
    profile_id: "Q-001",
    case_id: "Q-001",
    title: "Q-001 · G-0001 · Стамбул",
    category: "planning",
    group_id: "G-0001",
    group: fallbackGroups[0],
    summary: fallbackGroups[0].group_comment,
    qa_focus: "Проверяет учёт бюджета, ребёнка и ограничения на ночной прилёт.",
    expected_outcome_type: "recommendation",
    expected_entities: { flight_id: "FL-102", hotel_id: "HT-045" },
  },
  {
    profile_id: "Q-002",
    case_id: "Q-002",
    title: "Q-002 · G-0002 · Дубай",
    category: "planning",
    group_id: "G-0002",
    group: fallbackGroups[1],
    summary: fallbackGroups[1].group_comment,
    qa_focus: "Проверяет подбор тура вместо раздельной сборки.",
    expected_outcome_type: "recommendation",
    expected_entities: { flight_id: "FL-205", hotel_id: "HT-101", tour_id: "TR-020" },
  },
  {
    profile_id: "Q-017",
    case_id: "Q-017",
    title: "Q-017 · G-0003 · Бангкок",
    category: "planning",
    group_id: "G-0003",
    group: fallbackGroups[2],
    summary: fallbackGroups[2].group_comment,
    qa_focus: "Проверяет использование предпочтений из БД и комментариев.",
    expected_outcome_type: "recommendation",
    expected_entities: { flight_id: "FL-311", hotel_id: "HT-205" },
  },
];

const state = {
  profiles: fallbackProfiles,
  groups: fallbackGroups,
  selectedProfileId: fallbackProfiles[0].profile_id,
  sessionId: createSessionId(),
  messages: [],
  turnCount: 0,
};

const elements = {
  apiStatus: document.querySelector("#apiStatus"),
  memoryStatus: document.querySelector("#memoryStatus"),
  activeProfileTitle: document.querySelector("#activeProfileTitle"),
  categoryFilter: document.querySelector("#categoryFilter"),
  profileList: document.querySelector("#profileList"),
  profileSummary: document.querySelector("#profileSummary"),
  sessionTitle: document.querySelector("#sessionTitle"),
  newSessionButton: document.querySelector("#newSessionButton"),
  chatStream: document.querySelector("#chatStream"),
  chatForm: document.querySelector("#chatForm"),
  messageInput: document.querySelector("#messageInput"),
  sendButton: document.querySelector("#sendButton"),
  emptyInspector: document.querySelector("#emptyInspector"),
  inspectorContent: document.querySelector("#inspectorContent"),
  answerStrip: document.querySelector("#answerStrip"),
  outcomeTitle: document.querySelector("#outcomeTitle"),
  latencyPill: document.querySelector("#latencyPill"),
  entityGrid: document.querySelector("#entityGrid"),
  traceText: document.querySelector("#traceText"),
  understandingList: document.querySelector("#understandingList"),
  validationList: document.querySelector("#validationList"),
  rawJson: document.querySelector("#rawJson"),
};

const destinationNames = {
  IST: "Стамбул",
  DXB: "Дубай",
  BKK: "Бангкок",
  AYT: "Анталья",
  BCN: "Барселона",
  HKT: "Пхукет",
};

function createSessionId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID();
  }
  return "session-" + Math.random().toString(16).slice(2) + Date.now();
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatMoney(value) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  return new Intl.NumberFormat("ru-RU").format(Number(value)) + " ₽";
}

function compactList(value) {
  if (Array.isArray(value)) {
    return value.length ? value.join(", ") : "—";
  }
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  if (typeof value === "object") {
    return JSON.stringify(value, null, 0);
  }
  return String(value);
}

function setApiStatus(text, status) {
  elements.apiStatus.textContent = text;
  elements.apiStatus.classList.toggle("is-ok", status === "ok");
  elements.apiStatus.classList.toggle("is-error", status === "error");
}

function setMemoryStatus() {
  elements.memoryStatus.textContent = `Память: ${state.turnCount}`;
}

async function loadProfiles() {
  try {
    const response = await fetch("/api/scenarios");
    if (!response.ok) {
      throw new Error("HTTP " + response.status);
    }
    const payload = await response.json();
    state.groups = payload.groups?.length ? payload.groups : fallbackGroups;
    state.profiles = payload.profiles?.length
      ? payload.profiles
      : buildProfiles(payload.scenarios || fallbackProfiles, state.groups);
    state.selectedProfileId = state.profiles[0]?.profile_id || null;
    setApiStatus("API: готов", "ok");
  } catch (error) {
    setApiStatus("API: нет связи", "error");
  }

  renderCategoryFilter();
  renderProfileList();
  selectProfile(state.selectedProfileId, { resetSession: true });
}

function buildProfiles(scenarios, groups) {
  const groupsById = new Map(groups.map((group) => [group.group_id, group]));
  return scenarios.map((scenario) => {
    const group = groupsById.get(scenario.group_id);
    const destination = group?.destination;
    const destinationName = destinationNames[destination] || destination || "справка";
    return {
      profile_id: scenario.case_id,
      case_id: scenario.case_id,
      title: scenario.group_id
        ? `${scenario.case_id} · ${scenario.group_id} · ${destinationName}`
        : `${scenario.case_id} · ${destinationName}`,
      category: scenario.category,
      group_id: scenario.group_id,
      group,
      summary: group?.group_comment || scenario.notes,
      qa_focus: scenario.notes,
      expected_outcome_type: scenario.expected_outcome_type,
      expected_entities: scenario.expected_entities || {},
    };
  });
}

function renderCategoryFilter() {
  const categories = [...new Set(state.profiles.map((profile) => profile.category))].sort();
  elements.categoryFilter.innerHTML = [
    '<option value="all">Все</option>',
    ...categories.map(
      (category) => `<option value="${escapeHtml(category)}">${escapeHtml(category)}</option>`,
    ),
  ].join("");
}

function renderProfileList() {
  const selectedCategory = elements.categoryFilter.value || "all";
  const profiles = state.profiles.filter(
    (profile) => selectedCategory === "all" || profile.category === selectedCategory,
  );

  elements.profileList.innerHTML = profiles
    .map((profile) => {
      const selected = profile.profile_id === state.selectedProfileId ? " is-selected" : "";
      const groupText = profile.group_id || "без группы";
      const expected = profile.expected_outcome_type || "info";
      return `
        <button class="profile-card${selected}" type="button" data-profile-id="${escapeHtml(
          profile.profile_id,
        )}">
          <span class="profile-topline">
            <span class="profile-id">${escapeHtml(profile.case_id)}</span>
            <span class="profile-category">${escapeHtml(profile.category)}</span>
          </span>
          <strong>${escapeHtml(profile.summary || profile.title)}</strong>
          <span class="profile-footer">
            <span>${escapeHtml(groupText)}</span>
            <span>${escapeHtml(expected)}</span>
          </span>
        </button>
      `;
    })
    .join("");
}

function selectProfile(profileId, options = {}) {
  const profile = state.profiles.find((item) => item.profile_id === profileId) || state.profiles[0];
  if (!profile) {
    return;
  }

  state.selectedProfileId = profile.profile_id;
  if (options.resetSession) {
    resetConversation();
  }
  renderProfileList();
  renderProfileSummary(profile);
  elements.activeProfileTitle.textContent = profile.title;
  elements.sessionTitle.textContent = profile.title;
  setMemoryStatus();
}

function resetConversation() {
  state.sessionId = createSessionId();
  state.messages = [];
  state.turnCount = 0;
  elements.chatStream.innerHTML = "";
  elements.messageInput.value = "";
  elements.emptyInspector.classList.remove("is-hidden");
  elements.inspectorContent.classList.add("is-hidden");
}

function renderProfileSummary(profile) {
  const group = profile.group || {};
  const route = group.origin_city && group.destination
    ? `${group.origin_city} → ${group.destination}`
    : "—";

  elements.profileSummary.innerHTML = `
    <div class="summary-block">
      <span class="summary-label">Данные</span>
      <strong>${escapeHtml(route)}</strong>
      <span>${escapeHtml(dateRange(group))}</span>
      <span>${escapeHtml(formatMoney(group.budget_rub))}</span>
    </div>
    <div class="summary-block">
      <span class="summary-label">QA-фокус</span>
      <span>${escapeHtml(profile.qa_focus || "—")}</span>
    </div>
    <div class="summary-block">
      <span class="summary-label">Ожидание</span>
      <span>${escapeHtml(profile.expected_outcome_type || "—")}</span>
      <span>${escapeHtml(expectedEntitiesText(profile.expected_entities))}</span>
    </div>
  `;
}

function dateRange(group) {
  if (group.start_date && group.end_date) {
    return `${group.start_date} — ${group.end_date}`;
  }
  return "—";
}

function expectedEntitiesText(entities) {
  const pairs = Object.entries(entities || {}).filter(([, value]) => value);
  return pairs.length ? pairs.map(([key, value]) => `${key}: ${value}`).join(", ") : "—";
}

async function sendMessage(event) {
  event.preventDefault();
  const request = elements.messageInput.value.trim();
  if (!request) {
    elements.messageInput.focus();
    return;
  }

  const profile = state.profiles.find((item) => item.profile_id === state.selectedProfileId);
  appendMessage("user", request);
  elements.messageInput.value = "";
  elements.sendButton.disabled = true;
  elements.sendButton.textContent = "Ждем ответ";
  setApiStatus("API: запрос", "ok");

  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        profile_id: profile?.profile_id || null,
        group_id: profile?.group_id || null,
        request,
      }),
    });
    const payload = await response.json();
    if (!response.ok || !payload.ok) {
      throw new Error(payload.message || payload.error || "Agent request failed");
    }
    state.sessionId = payload.session_id || state.sessionId;
    state.turnCount = (payload.memory?.turn_count || 0) + 1;
    appendMessage("agent", payload.result?.final_answer?.answer || "Ответ пуст.", payload);
    setApiStatus("API: готов", "ok");
    setMemoryStatus();
    renderInspector(payload);
  } catch (error) {
    appendMessage("agent", error.message, { error: true });
    setApiStatus("API: ошибка", "error");
    renderError(error);
  } finally {
    elements.sendButton.disabled = false;
    elements.sendButton.textContent = "Отправить";
  }
}

function appendMessage(role, text, payload = null) {
  const message = document.createElement("article");
  message.className = `message ${role === "user" ? "is-user" : "is-agent"}`;
  const outcome = payload?.result?.final_answer?.outcome_type;
  const memoryUsed = payload?.memory?.used;
  message.innerHTML = `
    <div class="message-meta">
      <span>${role === "user" ? "Вы" : "Агент"}</span>
      ${outcome ? `<strong>${escapeHtml(outcomeLabel(outcome))}</strong>` : ""}
      ${memoryUsed ? "<strong>memory</strong>" : ""}
    </div>
    <p>${escapeHtml(text)}</p>
  `;
  elements.chatStream.append(message);
  elements.chatStream.scrollTop = elements.chatStream.scrollHeight;
}

function renderInspector(payload) {
  const result = payload.result || {};
  const finalAnswer = result.final_answer || {};
  const outcome = finalAnswer.outcome_type || "unknown";

  elements.emptyInspector.classList.add("is-hidden");
  elements.inspectorContent.classList.remove("is-hidden");
  elements.answerStrip.className = `answer-strip outcome-${outcome}`;
  elements.outcomeTitle.textContent = outcomeLabel(outcome);
  elements.latencyPill.textContent = `${payload.elapsed_ms} ms`;

  renderEntities(finalAnswer);
  elements.traceText.textContent = (result.node_trace || []).join(" -> ") || "—";
  renderKeyValues(elements.understandingList, {
    intent: result.understanding?.intent,
    route: result.context_plan?.route,
    destination: result.understanding?.destination,
    budget_rub: formatMoney(result.understanding?.budget_rub),
    constraints: result.understanding?.constraints,
    risk_flags: result.understanding?.risk_flags,
  });
  renderKeyValues(elements.validationList, {
    memory_used: payload.memory?.used,
    agent_request: payload.memory?.used ? payload.memory?.agent_request : "—",
    ok: result.validation?.ok,
    issues: result.validation?.issues,
    expected: currentProfile()?.expected_outcome_type,
    expected_entities: expectedEntitiesText(currentProfile()?.expected_entities),
  });
  elements.rawJson.textContent = JSON.stringify(payload, null, 2);
}

function renderError(error) {
  elements.emptyInspector.classList.add("is-hidden");
  elements.inspectorContent.classList.remove("is-hidden");
  elements.answerStrip.className = "answer-strip outcome-rejection";
  elements.outcomeTitle.textContent = "Ошибка";
  elements.latencyPill.textContent = "local";
  elements.entityGrid.innerHTML = "";
  elements.traceText.textContent = "—";
  renderKeyValues(elements.understandingList, {});
  renderKeyValues(elements.validationList, {});
  elements.rawJson.textContent = JSON.stringify({ error: error.message }, null, 2);
}

function currentProfile() {
  return state.profiles.find((item) => item.profile_id === state.selectedProfileId);
}

function outcomeLabel(outcome) {
  const labels = {
    info: "Справка",
    recommendation: "Рекомендация",
    clarification: "Уточнение",
    rejection: "Отказ",
    escalation: "Эскалация",
  };
  return labels[outcome] || outcome;
}

function renderEntities(finalAnswer) {
  const entities = [
    ["flight", finalAnswer.flight_id],
    ["hotel", finalAnswer.hotel_id],
    ["tour", finalAnswer.tour_id],
    ["total", formatMoney(finalAnswer.estimated_total_price)],
  ];

  elements.entityGrid.innerHTML = entities
    .map(
      ([label, value]) => `
        <div class="entity-tile">
          <div class="entity-label">${escapeHtml(label)}</div>
          <div class="entity-value">${escapeHtml(value || "—")}</div>
        </div>
      `,
    )
    .join("");
}

function renderKeyValues(target, values) {
  const entries = Object.entries(values).filter(([, value]) => value !== undefined);
  target.innerHTML = entries.length
    ? entries
        .map(
          ([key, value]) => `
            <div class="kv-row">
              <span class="kv-key">${escapeHtml(key)}</span>
              <span class="kv-value">${escapeHtml(compactList(value))}</span>
            </div>
          `,
        )
        .join("")
    : '<div class="kv-row"><span class="kv-key">status</span><span class="kv-value">—</span></div>';
}

elements.categoryFilter.addEventListener("change", renderProfileList);
elements.profileList.addEventListener("click", (event) => {
  const card = event.target.closest("[data-profile-id]");
  if (card) {
    selectProfile(card.dataset.profileId, { resetSession: true });
  }
});
elements.newSessionButton.addEventListener("click", () => {
  resetConversation();
  selectProfile(state.selectedProfileId, { resetSession: false });
});
elements.chatForm.addEventListener("submit", sendMessage);
elements.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    elements.chatForm.requestSubmit();
  }
});

loadProfiles();
