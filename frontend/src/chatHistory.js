/**
 * Persist chat threads in localStorage (per browser).
 * Each conversation has its own API session_id for backend continuity.
 */

export const CHATS_STORAGE_KEY = "mindbridge_chats_v1";

/** Stable id for server-side cross-chat memory (conversation_log.json keyed by user_id). */
export const BROWSER_USER_ID_KEY = "mindbridge_browser_user_id";

export function getOrCreateBrowserUserId() {
  try {
    let id = localStorage.getItem(BROWSER_USER_ID_KEY);
    if (id && id.trim()) return id.trim();
    id = crypto.randomUUID();
    localStorage.setItem(BROWSER_USER_ID_KEY, id);
    return id;
  } catch {
    return "default";
  }
}

const GREETING =
  "Hello, I'm MindBridge — a safe space to talk. How are you feeling today?";

const FOLLOW_UP_GREETING =
  "Hello again. I'm here whenever you're ready to talk.";

export function createConversation(greetingText = GREETING) {
  const id = crypto.randomUUID();
  const sessionId = crypto.randomUUID();
  const now = new Date().toISOString();
  return {
    id,
    sessionId,
    title: "New chat",
    mood: null,
    updatedAt: now,
    messages: [
      {
        role: "assistant",
        text: greetingText,
        time: now,
      },
    ],
  };
}

export function deriveTitle(messages) {
  const u = messages.find((m) => m.role === "user");
  if (!u?.text) return "New chat";
  const t = String(u.text).trim().replace(/\s+/g, " ");
  if (!t) return "New chat";
  return t.length > 44 ? `${t.slice(0, 44)}…` : t;
}

function serializeMessage(m) {
  return {
    ...m,
    time: m.time instanceof Date ? m.time.toISOString() : m.time,
  };
}

function deserializeMessage(m) {
  return {
    ...m,
    time: m.time ? new Date(m.time) : new Date(),
  };
}

function serializeConversation(c) {
  return {
    ...c,
    messages: c.messages.map(serializeMessage),
  };
}

export function deserializeConversation(c) {
  return {
    ...c,
    messages: (c.messages || []).map(deserializeMessage),
  };
}

export function loadChats() {
  try {
    const raw = localStorage.getItem(CHATS_STORAGE_KEY);
    if (!raw) return null;
    const data = JSON.parse(raw);
    if (!Array.isArray(data.conversations) || data.conversations.length === 0) {
      return null;
    }
    const conversations = data.conversations.map(deserializeConversation);
    let activeConversationId = data.activeConversationId;
    if (!conversations.some((c) => c.id === activeConversationId)) {
      activeConversationId = conversations[0].id;
    }
    return { conversations, activeConversationId };
  } catch {
    return null;
  }
}

export function saveChats(conversations, activeConversationId) {
  try {
    const payload = {
      version: 1,
      activeConversationId,
      conversations: conversations.map(serializeConversation),
    };
    localStorage.setItem(CHATS_STORAGE_KEY, JSON.stringify(payload));
  } catch (e) {
    console.warn("[MindBridge] Could not save chat history", e);
  }
}

export { GREETING, FOLLOW_UP_GREETING };
