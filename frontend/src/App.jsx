import { useState, useRef, useEffect, useMemo } from "react";
import "./App.css";
import {
  loadChats,
  saveChats,
  createConversation,
  deriveTitle,
  FOLLOW_UP_GREETING,
  getOrCreateBrowserUserId,
} from "./chatHistory.js";

/** Same-origin `/chat` in dev so Vite proxies to the API (see `vite.config.js`). Set `VITE_API_BASE_URL` for a full URL when not using the proxy. */
function chatUrl() {
  const base = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/$/, "");
  return base ? `${base}/chat` : "/chat";
}

function getInitialChatState() {
  const p = loadChats();
  if (p?.conversations?.length) {
    return { conversations: p.conversations, activeId: p.activeConversationId };
  }
  const c = createConversation();
  return { conversations: [c], activeId: c.id };
}

function getInitialTheme() {
  if (typeof window === "undefined") return "light";
  const stored = localStorage.getItem("mindbridge-theme");
  if (stored === "light" || stored === "dark") return stored;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function ThemeToggle({ theme, onToggle }) {
  const dark = theme === "dark";
  return (
    <button
      type="button"
      className={`theme-toggle ${dark ? "is-dark" : ""}`}
      onClick={() => onToggle(dark ? "light" : "dark")}
      aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
      title={dark ? "Light mode" : "Dark mode"}
    >
      <span className="theme-toggle-track">
        <span className="theme-toggle-knob" />
      </span>
    </button>
  );
}

const MOODS = [
  { label: "Anxious", emoji: "😰", color: "#d4a5a5", tip: "Take a slow breath. You're safe right now." },
  { label: "Sad", emoji: "😔", color: "#a5b4d4", tip: "It's okay to feel sad. I'm here with you." },
  { label: "Okay", emoji: "😐", color: "#c8c8a5", tip: "Steady days matter too. How can I help?" },
  { label: "Good", emoji: "🙂", color: "#a5d4b4", tip: "Glad to hear it! Let's keep that going." },
  { label: "Great", emoji: "😊", color: "#d4c5a5", tip: "Wonderful! What's bringing you joy today?" },
];

const AFFIRMATIONS = [
  "You are worthy of care and kindness — especially from yourself.",
  "It takes courage to reach out. You're doing that right now.",
  "Your feelings are valid, whatever they are.",
  "Healing isn't linear, and that's perfectly okay.",
  "You don't have to have it all figured out today.",
  "Small steps still move you forward.",
  "Asking for help is a sign of strength, not weakness.",
];

const TOOLS = [
  { id: "breathe",    icon: "🌬️", label: "Breathing",   desc: "4-7-8 calm technique" },
  { id: "journal",    icon: "📓", label: "Journal",      desc: "Guided reflection" },
  { id: "grounding",  icon: "🌿", label: "Grounding",    desc: "5-4-3-2-1 technique" },
  { id: "affirmation",icon: "✨", label: "Affirmation",  desc: "A kind word for you" },
];

const JOURNAL_PROMPTS = [
  "What is one small thing that went well today?",
  "What emotion am I carrying right now, and where do I feel it in my body?",
  "What would I say to a friend feeling exactly how I feel?",
  "What am I grateful for, even in a small way?",
  "What do I need most right now — and can I give it to myself?",
];

const SUGGESTIONS = [
  "I've been feeling overwhelmed lately",
  "Help me with a breathing exercise",
  "I'm struggling to sleep",
  "I feel anxious and don't know why",
  "I need some motivation today",
  "Can we talk about stress?",
];

/** Build council / competition JSON from on-screen chat (`text` → API-style `content`). */
function buildTranscriptPayload(messages, sessionId, selectedMood) {
  const toIso = (t) => {
    if (!t) return undefined;
    const d = t instanceof Date ? t : new Date(t);
    return Number.isNaN(d.getTime()) ? undefined : d.toISOString();
  };
  const rows = messages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .map((m) => {
      const content = (m.text ?? "").trim();
      const row = { role: m.role, content };
      const ts = toIso(m.time);
      if (ts) row.timestamp = ts;
      return row;
    });
  return {
    schema: "mindbridge.llm_council.transcript.v1",
    exported_at: new Date().toISOString(),
    session_id: sessionId || null,
    mood_selected: selectedMood || null,
    conversation: {
      id: sessionId || "local-session",
      messages: rows,
    },
    alternate_openai_format: {
      messages: rows.map(({ role, content }) => ({ role, content })),
    },
  };
}

function downloadCouncilTranscriptJson(payload) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "council_competition_chat_transcript.json";
  a.rel = "noopener";
  a.click();
  URL.revokeObjectURL(url);
}

function BreathingWidget({ onClose }) {
  const phases = [
    { label: "Inhale",  duration: 4, color: "#a5d4c4" },
    { label: "Hold",    duration: 7, color: "#c4a5d4" },
    { label: "Exhale",  duration: 8, color: "#a5b4d4" },
  ];
  const [phaseIdx, setPhaseIdx] = useState(0);
  const [count, setCount] = useState(phases[0].duration);
  const [running, setRunning] = useState(false);
  const [cycles, setCycles] = useState(0);
  const timerRef = useRef(null);
  const phaseRef = useRef(0);

  useEffect(() => {
    if (!running) { clearInterval(timerRef.current); return; }
    timerRef.current = setInterval(() => {
      setCount(c => {
        if (c <= 1) {
          const next = (phaseRef.current + 1) % phases.length;
          phaseRef.current = next;
          if (next === 0) setCycles(cy => cy + 1);
          setPhaseIdx(next);
          return phases[next].duration;
        }
        return c - 1;
      });
    }, 1000);
    return () => clearInterval(timerRef.current);
  }, [running]);

  const phase = phases[phaseIdx];

  return (
    <div className="widget-overlay" onClick={e => e.target === e.currentTarget && onClose()}>
      <div className="widget-card">
        <button type="button" className="widget-close" aria-label="Close" onClick={onClose}>✕</button>
        <h3 className="widget-title">4 · 7 · 8 Breathing</h3>
        <p className="widget-sub">A technique to calm your nervous system</p>

        <div className="breath-ring" style={{ "--bcolor": phase.color, "--running": running ? 1 : 0 }}>
          <div className="breath-inner">
            <span className="breath-phase">{phase.label}</span>
            <span className="breath-count">{count}</span>
          </div>
        </div>

        <div className="breath-phases">
          {phases.map((p, i) => (
            <div key={p.label} className={`phase-pill ${i === phaseIdx && running ? "active" : ""}`}
              style={{ "--pc": p.color }}>
              <span>{p.label}</span><span>{p.duration}s</span>
            </div>
          ))}
        </div>

        {cycles > 0 && <p className="cycles-done">✓ {cycles} cycle{cycles > 1 ? "s" : ""} completed</p>}

        <button type="button" className="widget-btn" onClick={() => {
          if (!running) { phaseRef.current = 0; setPhaseIdx(0); setCount(phases[0].duration); }
          setRunning(r => !r);
        }}>
          {running ? "Pause" : cycles > 0 ? "Continue" : "Begin"}
        </button>
      </div>
    </div>
  );
}

function GroundingWidget({ onClose }) {
  const steps = [
    { n: 5, sense: "things you can SEE",   color: "#a5d4b4" },
    { n: 4, sense: "things you can TOUCH", color: "#d4c5a5" },
    { n: 3, sense: "things you can HEAR",  color: "#a5b4d4" },
    { n: 2, sense: "things you can SMELL", color: "#d4a5c4" },
    { n: 1, sense: "thing you can TASTE",  color: "#c4a5a5" },
  ];
  const [step, setStep] = useState(0);
  const done = step >= steps.length;

  return (
    <div className="widget-overlay" onClick={e => e.target === e.currentTarget && onClose()}>
      <div className="widget-card">
        <button type="button" className="widget-close" aria-label="Close" onClick={onClose}>✕</button>
        <h3 className="widget-title">5-4-3-2-1 Grounding</h3>
        <p className="widget-sub">Bring yourself back to the present moment</p>
        {!done ? (
          <>
            <div className="grounding-step" style={{ "--gc": steps[step].color }}>
              <span className="grounding-num">{steps[step].n}</span>
              <span className="grounding-sense">{steps[step].sense}</span>
            </div>
            <p className="grounding-hint">Take your time. Notice each one fully.</p>
            <button type="button" className="widget-btn" onClick={() => setStep(s => s + 1)}>
              {step < steps.length - 1 ? "Next →" : "Finish"}
            </button>
          </>
        ) : (
          <div className="grounding-done">
            <div className="done-icon">🌿</div>
            <p>Well done. You're here, in this moment.</p>
            <button type="button" className="widget-btn" onClick={() => setStep(0)}>Do it again</button>
          </div>
        )}
        <div className="grounding-dots">
          {steps.map((_, i) => (
            <span key={i} className={`dot ${i < step ? "filled" : ""} ${i === step && !done ? "current" : ""}`} />
          ))}
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const init = getInitialChatState();
  const [conversations, setConversations] = useState(init.conversations);
  const [activeId, setActiveId] = useState(init.activeId);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [showSuggestions, setShowSuggestions] = useState(true);
  const [activeWidget, setActiveWidget] = useState(null);
  const [moodTip, setMoodTip] = useState(null);
  const [streakDay] = useState(Math.floor(Math.random() * 7) + 1);
  const affirmation = AFFIRMATIONS[Math.floor(Math.random() * AFFIRMATIONS.length)];
  const journalPrompt = JOURNAL_PROMPTS[Math.floor(Math.random() * JOURNAL_PROMPTS.length)];
  const browserUserId = useMemo(() => getOrCreateBrowserUserId(), []);
  const bottomRef = useRef(null);
  const textareaRef = useRef(null);
  const [theme, setTheme] = useState(getInitialTheme);

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeId) ?? conversations[0],
    [conversations, activeId],
  );

  const messages = activeConversation?.messages ?? [];
  const selectedMood = activeConversation?.mood ?? null;

  useEffect(() => {
    saveChats(conversations, activeId);
  }, [conversations, activeId]);

  useEffect(() => {
    if (activeConversation) {
      sessionStorage.setItem("mindbridge_session_id", activeConversation.sessionId);
    }
  }, [activeConversation]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("mindbridge-theme", theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "dark" ? "#12100e" : "#f3efe6");
  }, [theme]);

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, loading, activeId]);

  const autoResize = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  };

  const sendMessage = async (text) => {
    const userText = (text || input).trim();
    if (!userText) return;
    if (!activeConversation) return;
    const convId = activeConversation.id;
    const moodForSend = activeConversation.mood;
    const sessionIdForApi = activeConversation.sessionId;
    setInput("");
    setShowSuggestions(false);
    if (textareaRef.current) textareaRef.current.style.height = "auto";

    // Build API payload synchronously. Do NOT derive this inside setConversations — React batches
    // updates, so the updater runs after fetch() reads `messages` and the list would still be [].
    const userMsg = { role: "user", text: userText, time: new Date() };
    const nextMsgs = [...activeConversation.messages, userMsg];
    const historyForApi = nextMsgs.map((m) => ({
      role: m.role,
      content: (m.text ?? m.content ?? "").trim(),
    }));

    setConversations((prev) =>
      prev.map((c) => {
        if (c.id !== convId) return c;
        return {
          ...c,
          messages: nextMsgs,
          title: deriveTitle(nextMsgs),
          updatedAt: new Date().toISOString(),
        };
      }),
    );

    setLoading(true);
    const moodCtx = moodForSend ? `The user is feeling ${moodForSend}. ` : "";
    try {
      const res = await fetch(chatUrl(), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: historyForApi,
          mood: moodForSend,
          session_id: sessionIdForApi,
          user_id: browserUserId,
          system: moodCtx
            ? `${moodCtx}Optional tone hint for the model; primary instructions are server-side (Track B).`
            : undefined,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const detail = typeof data?.detail === "string" ? data.detail : JSON.stringify(data?.detail || data);
        throw new Error(detail || res.statusText);
      }
      const newSessionId = data.session_id || sessionIdForApi;
      const snippets = Array.isArray(data.rag_snippets) ? data.rag_snippets : [];
      const signals = data.signals && typeof data.signals === "object" ? data.signals : null;
      const crisis = !!data.crisis;
      const riskLevel = typeof data.risk_level === "string" ? data.risk_level : "routine";
      const assistMsg = {
        role: "assistant",
        text: data.response || data.message || "I'm here for you. Can you tell me more?",
        ragSnippets: snippets,
        signals,
        crisis,
        riskLevel,
        time: new Date(),
      };
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== convId) return c;
          const nextMsgs = [...c.messages, assistMsg];
          return {
            ...c,
            sessionId: newSessionId,
            messages: nextMsgs,
            title: deriveTitle(nextMsgs),
            updatedAt: new Date().toISOString(),
          };
        }),
      );
    } catch (e) {
      const hint = e?.message ? ` (${e.message})` : "";
      const errMsg = {
        role: "assistant",
        text: `I'm having trouble connecting${hint}. From the project root run: python -m uvicorn api_bridge:app --port 8000, keep it running, then try again. For API key errors, set QWEN_API_KEY in .env.`,
        time: new Date(),
        error: true,
      };
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== convId) return c;
          const nextMsgs = [...c.messages, errMsg];
          return {
            ...c,
            messages: nextMsgs,
            updatedAt: new Date().toISOString(),
          };
        }),
      );
    } finally {
      setLoading(false);
    }
  };

  const handleKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  };

  const handleTool = (id) => {
    setSidebarOpen(false);
    if (id === "breathe") setActiveWidget("breathe");
    else if (id === "grounding") setActiveWidget("grounding");
    else if (id === "journal") sendMessage(`Help me reflect on this journal prompt: "${journalPrompt}"`);
    else if (id === "affirmation") {
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== activeId) return c;
          const nextMsgs = [
            ...c.messages,
            { role: "assistant", text: `✨ ${affirmation}`, time: new Date(), isAffirmation: true },
          ];
          return { ...c, messages: nextMsgs, updatedAt: new Date().toISOString() };
        }),
      );
      setShowSuggestions(false);
    }
  };

  const handleMood = (mood) => {
    const next = selectedMood === mood ? null : mood;
    setConversations((prev) =>
      prev.map((c) => (c.id === activeId ? { ...c, mood: next } : c)),
    );
    if (next) {
      const m = MOODS.find((x) => x.label === next);
      setMoodTip(m?.tip);
      setTimeout(() => setMoodTip(null), 3500);
    } else setMoodTip(null);
  };

  const startNewChat = () => {
    const nc = createConversation(FOLLOW_UP_GREETING);
    setConversations((prev) => [nc, ...prev]);
    setActiveId(nc.id);
    sessionStorage.setItem("mindbridge_session_id", nc.sessionId);
    setShowSuggestions(true);
    setInput("");
    setSidebarOpen(false);
  };

  const selectConversation = (id) => {
    const conv = conversations.find((c) => c.id === id);
    if (!conv) return;
    setActiveId(id);
    sessionStorage.setItem("mindbridge_session_id", conv.sessionId);
    setShowSuggestions(conv.messages.length <= 1);
    setSidebarOpen(false);
  };

  const deleteConversation = (e, id) => {
    e.stopPropagation();
    const next = conversations.filter((c) => c.id !== id);
    const list = next.length ? next : [createConversation(FOLLOW_UP_GREETING)];
    setConversations(list);
    if (activeId === id) {
      const na = list[0];
      setActiveId(na.id);
      sessionStorage.setItem("mindbridge_session_id", na.sessionId);
      setShowSuggestions(na.messages.length <= 1);
    }
  };

  const sortedConversations = useMemo(
    () => [...conversations].sort((a, b) => new Date(b.updatedAt) - new Date(a.updatedAt)),
    [conversations],
  );

  const formatTime = (d) => {
    const x = d instanceof Date ? d : new Date(d);
    return x.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };

  const exportChatJson = () => {
    const sid = sessionStorage.getItem("mindbridge_session_id") || "";
    const payload = buildTranscriptPayload(messages, sid, selectedMood);
    downloadCouncilTranscriptJson(payload);
  };

  return (
    <div className="app">
      {activeWidget === "breathe"   && <BreathingWidget onClose={() => setActiveWidget(null)} />}
      {activeWidget === "grounding" && <GroundingWidget onClose={() => setActiveWidget(null)} />}

      <div className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-header">
          <div className="brand"><div className="brand-icon">M</div><span>MindBridge</span></div>
          <button type="button" className="close-sidebar" aria-label="Close menu" onClick={() => setSidebarOpen(false)}>✕</button>
        </div>

        <div className="streak-bar">
          <span style={{ fontSize: "20px" }}>🔥</span>
          <div style={{ flex: 1 }}>
            <p className="streak-label">Check-in streak</p>
            <div className="streak-dots">
              {Array.from({ length: 7 }).map((_, i) => (
                <span key={i} className={`streak-dot ${i < streakDay ? "lit" : ""}`} />
              ))}
            </div>
          </div>
          <span className="streak-num">{streakDay}d</span>
        </div>

        <div className="sidebar-section chat-history-section">
          <div className="chat-history-header">
            <p className="sidebar-label">Chats</p>
            <button type="button" className="chat-history-new" onClick={startNewChat}>
              + New
            </button>
          </div>
          <ul className="chat-history-list" role="list">
            {sortedConversations.map((c) => (
              <li key={c.id} className="chat-history-row">
                <button
                  type="button"
                  className={`chat-history-item ${c.id === activeId ? "active" : ""}`}
                  onClick={() => selectConversation(c.id)}
                >
                  <span className="chat-history-title">{c.title || "New chat"}</span>
                  <span className="chat-history-meta">
                    {new Date(c.updatedAt).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                    })}
                  </span>
                </button>
                <button
                  type="button"
                  className="chat-history-delete"
                  aria-label={`Delete chat ${c.title || "New chat"}`}
                  onClick={(ev) => deleteConversation(ev, c.id)}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="sidebar-section">
          <p className="sidebar-label">How are you feeling?</p>
          <div className="mood-grid">
            {MOODS.map(m => (
              <button type="button" key={m.label} className={`mood-btn ${selectedMood === m.label ? "active" : ""}`}
                style={{ "--mood-color": m.color }} onClick={() => handleMood(m.label)}>
                <span className="mood-emoji">{m.emoji}</span>
                <span className="mood-label">{m.label}</span>
              </button>
            ))}
          </div>
          {moodTip && <div className="mood-tip">{moodTip}</div>}
        </div>

        <div className="sidebar-section">
          <p className="sidebar-label">Wellness tools</p>
          <div className="tools-grid">
            {TOOLS.map(t => (
              <button type="button" key={t.id} className="tool-card" onClick={() => handleTool(t.id)}>
                <span className="tool-icon">{t.icon}</span>
                <span className="tool-label">{t.label}</span>
                <span className="tool-desc">{t.desc}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="sidebar-section">
          <p className="sidebar-label">Today's affirmation</p>
          <div className="affirmation-card">
            <span style={{ fontSize: "18px" }}>✨</span>
            <p>{affirmation}</p>
          </div>
        </div>

        <div className="sidebar-section">
          <p className="sidebar-label">Appearance</p>
          <div className="theme-row">
            <span className="theme-row-label">Dark mode</span>
            <ThemeToggle theme={theme} onToggle={setTheme} />
          </div>
        </div>

        <div className="sidebar-section">
          <p className="sidebar-label">India — crisis &amp; mental health</p>
          <a href="https://telemanas.mohfw.gov.in" target="_blank" rel="noreferrer" className="resource-link urgent">
            <span className="resource-emoji" aria-hidden>📞</span>
            <span><strong>Tele MANAS</strong> — 14416 / 1800-891-4416</span>
          </a>
          <a href="tel:18005990019" className="resource-link">
            <span className="resource-emoji" aria-hidden>☎️</span>
            <span><strong>KIRAN</strong> — 1800-599-0019</span>
          </a>
          <a href="tel:9152987821" className="resource-link">
            <span className="resource-emoji" aria-hidden>💬</span>
            <span><strong>iCall</strong> — 9152987821 (Mon–Sat, daytime)</span>
          </a>
          <a href="tel:112" className="resource-link">
            <span className="resource-emoji" aria-hidden>🆘</span>
            <span><strong>Emergency</strong> — 112</span>
          </a>
          <a href="https://findahelpline.com" target="_blank" rel="noreferrer" className="resource-link">
            <span className="resource-emoji" aria-hidden>🌍</span>
            <span>Find a helpline (outside India)</span>
          </a>
        </div>

        <div className="sidebar-footer">
          <button type="button" className="export-json-btn" onClick={exportChatJson}>Export chat as JSON</button>
          <button type="button" className="clear-btn" onClick={startNewChat}>Start new conversation</button>
          <p className="disclaimer">MindBridge is an AI companion, not a clinician. If you may be in danger, use the numbers above or go to your nearest emergency department.</p>
        </div>
      </div>

      {sidebarOpen && <div className="overlay" onClick={() => setSidebarOpen(false)} />}

      <div className="chat-area">
        <header className="chat-header">
          <button type="button" className="menu-btn" aria-label="Open menu" onClick={() => setSidebarOpen(true)}>
            <span /><span /><span />
          </button>
          <div className="header-center">
            <div className="status-dot" />
            <span>MindBridge</span>
            {selectedMood && (
              <div className="mood-badge" style={{ "--mood-color": MOODS.find(m => m.label === selectedMood)?.color }}>
                {MOODS.find(m => m.label === selectedMood)?.emoji} {selectedMood}
              </div>
            )}
          </div>
          <div className="header-actions">
            <ThemeToggle theme={theme} onToggle={setTheme} />
            <button type="button" className="icon-btn" title="Breathing exercise" aria-label="Breathing exercise" onClick={() => setActiveWidget("breathe")}>🌬️</button>
            <button type="button" className="icon-btn" title="Grounding exercise" aria-label="Grounding exercise" onClick={() => setActiveWidget("grounding")}>🌿</button>
            <button type="button" className="icon-btn" title="Download chat as JSON (for LLM council / competition)" aria-label="Export chat" onClick={exportChatJson}>⬇</button>
            <button type="button" className="icon-btn" onClick={startNewChat} title="New chat" aria-label="New chat">↺</button>
          </div>
        </header>

        <div className="messages">
          <div className="session-label">
            Today · {new Date().toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" })}
          </div>

          {messages.map((msg, i) => (
            <div key={i} className={`msg-row ${msg.role} ${msg.isAffirmation ? "affirmation-msg" : ""}`}>
              {msg.role === "assistant" && <div className="avatar">M</div>}
              <div className="bubble-wrap">
                {msg.role === "assistant" && msg.crisis && (
                  <span className="risk-chip crisis">Crisis support</span>
                )}
                {msg.role === "assistant" && !msg.crisis && msg.riskLevel === "elevated" && (
                  <span className="risk-chip elevated">Helplines added</span>
                )}
                <div
                  className={`bubble ${msg.error ? "error" : ""} ${msg.isAffirmation ? "affirmation-bubble" : ""} ${
                    msg.role === "assistant" && msg.crisis ? "crisis-reply" : ""
                  } ${msg.role === "assistant" && !msg.crisis && msg.riskLevel === "elevated" ? "elevated-reply" : ""}`}
                >
                  {msg.text}
                </div>
                {msg.role === "assistant" && msg.ragSnippets?.length > 0 && (
                  <details className="rag-context">
                    <summary>Examples from the mental-health response library used as context ({msg.ragSnippets.length})</summary>
                    <ul>
                      {msg.ragSnippets.map((s, j) => (
                        <li key={j}>{s}</li>
                      ))}
                    </ul>
                  </details>
                )}
                {msg.role === "assistant" && msg.signals && (
                  <details className="rag-context signal-panel">
                    <summary>Signal summary (classifier + text cues)</summary>
                    <ul className="signal-list">
                      <li><strong>Emotion</strong>: {msg.signals.emotion} ({Math.round((msg.signals.confidence || 0) * 100)}%)</li>
                      <li><strong>Valence / arousal</strong>: {msg.signals.valence} / {msg.signals.arousal}</li>
                      <li><strong>Implicit concern flag</strong>: {msg.signals.implicit_concern ? "yes" : "no"}</li>
                      {msg.signals.distress_lexicon_hits?.length > 0 && (
                        <li><strong>Word cues</strong>: {msg.signals.distress_lexicon_hits.join(", ")}</li>
                      )}
                      {msg.signals.latent_need_note && (
                        <li className="signal-note">{msg.signals.latent_need_note}</li>
                      )}
                    </ul>
                  </details>
                )}
                <span className="msg-time">{formatTime(msg.time)}</span>
              </div>
            </div>
          ))}

          {loading && (
            <div className="msg-row assistant">
              <div className="avatar">M</div>
              <div className="bubble typing"><span /><span /><span /></div>
            </div>
          )}

          {showSuggestions && !loading && (
            <div className="suggestions">
              <p className="suggestions-label">You might want to say…</p>
              <div className="suggestion-chips">
                {SUGGESTIONS.map(s => (
                  <button type="button" key={s} className="chip" onClick={() => sendMessage(s)}>{s}</button>
                ))}
              </div>
              <p className="suggestions-label" style={{ marginTop: "1.25rem" }}>Or try a wellness tool</p>
              <div className="quick-tool-row">
                {TOOLS.map(t => (
                  <button type="button" key={t.id} className="quick-tool-btn" onClick={() => handleTool(t.id)}>
                    <span style={{ fontSize: "16px" }}>{t.icon}</span>
                    <span>{t.label}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        <div className="input-area">
          <textarea ref={textareaRef} className="input-box"
            placeholder="Share what's on your mind…"
            value={input}
            onChange={e => { setInput(e.target.value); autoResize(); }}
            onKeyDown={handleKey} rows={1} />
          <button
            type="button"
            className={`send-btn ${input.trim() ? "ready" : ""}`}
            aria-label="Send message"
            onClick={() => sendMessage()}
            disabled={!input.trim() || loading}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <path d="M22 2L11 13" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              <path d="M22 2L15 22L11 13L2 9L22 2Z" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  );
}
