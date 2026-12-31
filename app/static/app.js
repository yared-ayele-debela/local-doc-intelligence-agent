(() => {
  "use strict";

  const state = {
    view: "chat",
    workflow: "summarize",
    documents: [],
    workspaces: [],
    tags: [],
    pollTimer: null,
    sessions: [],
    activeSessionId: null,
    activeSession: null,
    viewerOpen: false,
    viewerDoc: null,
    viewerPage: 1,
    viewerTotalPages: 1,
    viewerMode: "pdf",
    viewerCitation: null,
    streamController: null,
    lastExtractData: null,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function displayFilename(name) {
    if (!name) return "unknown";
    return String(name).replace(/^[a-f0-9]{32}_/i, "");
  }

  function formatBytes(bytes) {
    if (bytes == null) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    $("toastStack").appendChild(toast);
    setTimeout(() => toast.remove(), 4200);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok) {
      const detail = data?.detail || `Request failed (${res.status})`;
      throw new Error(detail);
    }
    return data;
  }

  // Safe Markdown + clickable inline citation renderer
  function renderAnswerHtml(rawText, citations = []) {
    const citationLookup = new Map();
    for (const c of citations || []) {
      const key = `${displayFilename(c.source).toLowerCase()}::${c.page}`;
      citationLookup.set(key, c);
      citationLookup.set(`${String(c.source).toLowerCase()}::${c.page}`, c);
    }

    let text = escapeHtml(rawText || "");

    // Fenced code blocks
    const codeBlocks = [];
    text = text.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, _lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${code}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    // Inline code
    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");

    // Bold & italic
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,;:)!?]|$)/g, "$1<em>$2</em>");

    // Clickable inline citations: [filename, p. N] or [filename, pp. N-M]
    text = text.replace(
      /\[([^\[\],;]+?),\s*(?:pp?\.?|pages?)\s*(\d+)(?:\s*[-–—]\s*(\d+))?\]/gi,
      (full, rawSrc, pStart, pEnd) => {
        const page = parseInt(pStart, 10);
        const cleanSrc = rawSrc.trim();
        const found =
          citationLookup.get(`${cleanSrc.toLowerCase()}::${page}`) ||
          citationLookup.get(`${displayFilename(cleanSrc).toLowerCase()}::${page}`);
        const resolvedSource = found ? found.source : cleanSrc;
        const unverifiedClass = found && found.verified === false ? " unverified" : "";
        const label = pEnd
          ? `${displayFilename(resolvedSource)}, pp. ${pStart}–${pEnd}`
          : `${displayFilename(resolvedSource)}, p. ${pStart}`;
        const snippetAttr = found?.snippet ? escapeHtml(found.snippet) : "";
        const verifiedAttr = found ? String(Boolean(found.verified)) : "true";
        const scoreAttr = found?.score != null ? String(found.score) : "";
        return `<button type="button" class="inline-cite${unverifiedClass}" data-cite-source="${escapeHtml(resolvedSource)}" data-cite-page="${page}" data-cite-snippet="${snippetAttr}" data-cite-verified="${verifiedAttr}" data-cite-score="${scoreAttr}">${escapeHtml(label)}</button>`;
      }
    );

    // Block formatting (headings, lists, paragraphs)
    const lines = text.split(/\r?\n/);
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }
      if (/^@@CODEBLOCK_\d+@@$/.test(trimmed)) {
        closeLists();
        out.push(trimmed);
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
      if (hMatch) {
        closeLists();
        const level = hMatch[1].length;
        out.push(`<h${level}>${hMatch[2]}</h${level}>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${ulMatch[1]}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${olMatch[1]}</li>`);
        continue;
      }
      closeLists();
      out.push(`<p>${trimmed}</p>`);
    }
    closeLists();

    let html = out.join("\n");
    codeBlocks.forEach((block, i) => {
      html = html.replace(`@@CODEBLOCK_${i}@@`, block);
    });
    return html;
  }

  // --- Health & Theme ---
  function initTheme() {
    const saved = localStorage.getItem("docintel_theme");
    const theme = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", theme);
  }

  function toggleTheme() {
    const curr = document.documentElement.getAttribute("data-theme") || "light";
    const next = curr === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("docintel_theme", next);
  }

  async function refreshHealth() {
    const dot = $("statusDot");
    const text = $("statusText");
    try {
      const h = await apiJson("/health");
      if (h.ollama === "connected") {
        const missing = h.models && (!h.models.chat_available || !h.models.embed_available);
        dot.className = missing ? "status-dot" : "status-dot ok";
        text.textContent = missing ? "Assistant setup needed" : "Assistant ready";
      } else {
        dot.className = "status-dot err";
        text.textContent = "Assistant offline";
      }
    } catch {
      dot.className = "status-dot err";
      text.textContent = "Service unavailable";
    }
  }

  // --- Documents & Workspaces ---
  async function refreshDocuments() {
    try {
      const [docData, wsData] = await Promise.all([
        apiJson("/documents"),
        apiJson("/workspaces"),
      ]);
      state.documents = docData.documents || [];
      state.workspaces = wsData.workspaces || [];
      state.tags = wsData.tags || [];
      renderDocuments();
      syncDocumentSelects();
      syncWorkspaceSelects();
      scheduleStatusPolling();
    } catch (err) {
      showToast(`Could not load documents: ${err.message}`, "error");
    }
  }

  function scheduleStatusPolling() {
    const pending = state.documents.filter((d) => d.status === "queued" || d.status === "indexing");
    if (!pending.length) {
      if (state.pollTimer) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
      return;
    }
    if (state.pollTimer) return;
    state.pollTimer = setInterval(async () => {
      const activePending = state.documents.filter((d) => d.status === "queued" || d.status === "indexing");
      if (!activePending.length) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        return;
      }
      let finishedAny = false;
      for (const doc of activePending) {
        try {
          const st = await apiJson(`/documents/${encodeURIComponent(doc.doc_id)}/status`);
          Object.assign(doc, st);
          if (st.status === "indexed") {
            showToast(`${st.filename} is ready.`, "success");
            finishedAny = true;
          } else if (st.status === "failed" || st.status === "no_text_found") {
            showToast(`Could not process ${st.filename}.`, "error");
            finishedAny = true;
          }
        } catch {}
      }
      renderDocuments();
      if (finishedAny) {
        await refreshDocuments();
        renderChatFeed();
      }
    }, 1400);
  }

  function syncWorkspaceSelects() {
    const wsOpts = state.workspaces
      .map((w) => `<option value="${escapeHtml(w.name)}">${escapeHtml(w.name)} (${w.count})</option>`)
      .join("");
    const chatWs = $("chatWorkspaceSelect");
    const prevChat = chatWs.value;
    chatWs.innerHTML = `<option value="">All</option>` + wsOpts;
    if ([...chatWs.options].some((o) => o.value === prevChat)) chatWs.value = prevChat;

    const searchWs = $("searchWorkspaceSelect");
    const prevSearch = searchWs.value;
    searchWs.innerHTML = `<option value="">All workspaces</option>` + wsOpts;
    if ([...searchWs.options].some((o) => o.value === prevSearch)) searchWs.value = prevSearch;
  }

  function renderDocuments() {
    const list = $("documentList");
    $("docCountPill").textContent = String(state.documents.length);
    if (!state.documents.length) {
      list.innerHTML = `<div class="list-empty">No documents yet. Drop a file above to get started.</div>`;
      return;
    }
    list.innerHTML = state.documents
      .map((doc) => {
        const cleanName = doc.filename || displayFilename(doc.stored_filename);
        const docKey = doc.doc_id || doc.stored_filename || doc.filename;
        const storedKey = doc.stored_filename || doc.filename;
        const ext = (doc.extension || "").replace(".", "") || "doc";
        const active = (state.viewerDoc === storedKey || state.viewerDoc === docKey) && state.viewerOpen ? " active" : "";
        const sizeStr = doc.size_bytes ? ` · ${formatBytes(doc.size_bytes)}` : "";
        const isPending = doc.status === "queued" || doc.status === "indexing";
        const isFailed = doc.status === "failed" || doc.status === "no_text_found";
        const pageNum = doc.pages || 1;
        const metaLine = isPending
          ? "Processing…"
          : isFailed
            ? "Could not read file"
            : `${pageNum} ${pageNum === 1 ? "page" : "pages"}${sizeStr}`;

        const pills = [];
        if (isPending) pills.push(`<span class="mini-pill indexing">Processing…</span>`);
        if (isFailed) pills.push(`<span class="mini-pill failed">Failed</span>`);
        if (doc.workspace && doc.workspace !== "default") pills.push(`<span class="mini-pill ws">${escapeHtml(doc.workspace)}</span>`);
        for (const t of (doc.tags || []).slice(0, 3)) {
          pills.push(`<span class="mini-pill">#${escapeHtml(t)}</span>`);
        }

        return `
          <div class="list-item${active}" data-doc-open="${escapeHtml(storedKey)}" title="${escapeHtml(cleanName)}">
            <span class="ext-tag ${escapeHtml(ext)}">${escapeHtml(ext)}</span>
            <div class="list-item-main">
              <div class="list-item-title">${escapeHtml(cleanName)}</div>
              <div class="list-item-meta">${metaLine}</div>
              ${pills.length ? `<div class="doc-tags-row">${pills.join("")}</div>` : ""}
            </div>
            <div class="item-actions">
              <button class="icon-btn" data-doc-edit="${escapeHtml(docKey)}" title="Edit workspace & tags" aria-label="Edit metadata for ${escapeHtml(cleanName)}">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="13" height="13">
                  <path d="M12 20h9"></path>
                  <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path>
                </svg>
              </button>
              <button class="icon-btn danger" data-doc-delete="${escapeHtml(docKey)}" title="Delete document" aria-label="Delete ${escapeHtml(cleanName)}">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14">
                  <polyline points="3 6 5 6 21 6"></polyline>
                  <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
                </svg>
              </button>
            </div>
          </div>`;
      })
      .join("");
  }

  function syncDocumentSelects() {
    const readyDocs = state.documents.filter((d) => !d.status || d.status === "indexed");
    const optionsHtml = readyDocs
      .map((d) => `<option value="${escapeHtml(d.stored_filename || d.filename)}">${escapeHtml(d.filename || displayFilename(d.stored_filename))}</option>`)
      .join("");

    const allOpt = `<option value="">All documents</option>`;
    for (const id of ["chatScopeSelect", "searchDocSelect"]) {
      const el = $(id);
      const prev = el.value;
      el.innerHTML = allOpt + optionsHtml;
      if ([...el.options].some((o) => o.value === prev)) el.value = prev;
    }

    for (const id of ["sumDocSelect", "extractDocSelect"]) {
      const el = $(id);
      const prev = el.value;
      el.innerHTML = optionsHtml || `<option value="">Upload a document first</option>`;
      if ([...el.options].some((o) => o.value === prev)) el.value = prev;
    }

    const compareBox = $("compareDocCheckboxes");
    const checked = new Set([...compareBox.querySelectorAll("input:checked")].map((i) => i.value));
    if (!readyDocs.length) {
      compareBox.innerHTML = `<div class="muted">Upload at least 2 documents to compare them.</div>`;
    } else {
      compareBox.innerHTML = readyDocs
        .map((d) => {
          const val = d.stored_filename || d.filename;
          const isChecked = checked.has(val) ? "checked" : "";
          return `
            <label class="doc-checkbox" title="${escapeHtml(d.filename)}">
              <input type="checkbox" value="${escapeHtml(val)}" ${isChecked} />
              <span>${escapeHtml(d.filename)}</span>
            </label>`;
        })
        .join("");
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const workspace = ($("uploadWorkspaceInput").value || "").trim() || "default";
    const tags = ($("uploadTagsInput").value || "").trim();

    const progress = $("uploadProgress");
    const progressText = $("uploadProgressText");
    const progressFill = $("uploadProgressFill");
    progress.classList.remove("hidden");

    let queuedCount = 0;
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      progressText.textContent = `Uploading ${file.name} (${i + 1}/${files.length})…`;
      progressFill.style.width = `${Math.round(((i + 0.5) / files.length) * 100)}%`;

      const form = new FormData();
      form.append("file", file);
      form.append("workspace", workspace);
      form.append("tags", tags);
      try {
        const res = await apiJson("/documents/upload", { method: "POST", body: form });
        queuedCount++;
        if (res.status === "already_indexed") {
          showToast(`${file.name} is already in your library.`, "info");
        } else if (res.status === "queued" || res.status === "indexing") {
          showToast(`Processing ${file.name}…`, "info");
        } else {
          showToast(`${file.name} is ready.`, "success");
        }
      } catch (err) {
        showToast(`Failed to upload ${file.name}: ${err.message}`, "error");
      }
      progressFill.style.width = `${Math.round(((i + 1) / files.length) * 100)}%`;
    }

    setTimeout(() => progress.classList.add("hidden"), 450);
    if (queuedCount > 0) {
      await refreshDocuments();
      renderChatFeed();
    }
  }

  async function handleEditDocumentMetadata(docId) {
    const doc = state.documents.find((d) => d.doc_id === docId || d.stored_filename === docId);
    if (!doc) return;
    const nextWs = prompt(`Workspace for "${doc.filename}":`, doc.workspace || "default");
    if (nextWs === null) return;
    const nextTagsRaw = prompt(`Comma-separated tags for "${doc.filename}":`, (doc.tags || []).join(", "));
    if (nextTagsRaw === null) return;
    const nextTags = nextTagsRaw.split(",").map((t) => t.trim()).filter(Boolean);
    try {
      await apiJson(`/documents/${encodeURIComponent(doc.doc_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace: nextWs.trim() || "default", tags: nextTags }),
      });
      showToast(`Updated metadata for ${doc.filename}.`, "success");
      await refreshDocuments();
    } catch (err) {
      showToast(`Update failed: ${err.message}`, "error");
    }
  }

  async function handleDeleteDocument(docId) {
    const doc = state.documents.find((d) => d.doc_id === docId || d.stored_filename === docId);
    const clean = doc ? doc.filename : displayFilename(docId);
    if (!confirm(`Delete "${clean}" from the index and disk?`)) return;
    try {
      await apiJson(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      showToast(`Deleted ${clean}.`, "success");
      if (doc && (state.viewerDoc === doc.stored_filename || state.viewerDoc === doc.doc_id)) {
        closeViewer();
      }
      await refreshDocuments();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, "error");
    }
  }

  // --- Sessions ---
  async function refreshSessions() {
    try {
      const data = await apiJson("/sessions");
      state.sessions = data.sessions || [];
      renderSessions();
    } catch (err) {
      showToast(`Could not load sessions: ${err.message}`, "error");
    }
  }

  function renderSessions() {
    const list = $("sessionList");
    if (!state.sessions.length) {
      list.innerHTML = `<div class="list-empty">No saved chats yet. Ask a question or click + New.</div>`;
      return;
    }
    list.innerHTML = state.sessions
      .map((s) => {
        const active = s.id === state.activeSessionId ? " active" : "";
        const sumDot = s.has_summary ? " · summarized" : "";
        return `
          <div class="list-item${active}" data-session-open="${escapeHtml(s.id)}">
            <div class="list-item-main">
              <div class="list-item-title">${escapeHtml(s.title)}</div>
              <div class="list-item-meta">${s.message_count} msgs${sumDot}</div>
            </div>
            <div class="item-actions">
              <button class="icon-btn danger" data-session-delete="${escapeHtml(s.id)}" title="Delete session" aria-label="Delete session">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14">
                  <polyline points="3 6 5 6 21 6"></polyline>
                  <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
                </svg>
              </button>
            </div>
          </div>`;
      })
      .join("");
  }

  async function createNewSession() {
    const session = await apiJson("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    state.activeSessionId = session.id;
    state.activeSession = { ...session, messages: [] };
    localStorage.setItem("docintel_active_session", session.id);
    await refreshSessions();
    updateSessionHeader();
    renderChatFeed();
    return session;
  }

  async function selectSession(sessionId) {
    try {
      const session = await apiJson(`/sessions/${encodeURIComponent(sessionId)}`);
      state.activeSessionId = session.id;
      state.activeSession = session;
      localStorage.setItem("docintel_active_session", session.id);
      renderSessions();
      updateSessionHeader();
      renderChatFeed();
      switchView("chat");
    } catch (err) {
      showToast(`Could not open session: ${err.message}`, "error");
    }
  }

  async function handleDeleteSession(sessionId) {
    if (!confirm("Delete this chat session and its messages?")) return;
    try {
      await apiJson(`/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
      if (state.activeSessionId === sessionId) {
        state.activeSessionId = null;
        state.activeSession = null;
        localStorage.removeItem("docintel_active_session");
      }
      await refreshSessions();
      if (!state.activeSessionId && state.sessions.length) {
        await selectSession(state.sessions[0].id);
      } else {
        updateSessionHeader();
        renderChatFeed();
      }
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, "error");
    }
  }

  async function handleRenameSession() {
    if (!state.activeSessionId || !state.activeSession) return;
    const nextTitle = prompt("Rename chat session:", state.activeSession.title);
    if (!nextTitle || !nextTitle.trim()) return;
    try {
      const updated = await apiJson(`/sessions/${encodeURIComponent(state.activeSessionId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: nextTitle.trim() }),
      });
      state.activeSession = updated;
      updateSessionHeader();
      await refreshSessions();
    } catch (err) {
      showToast(`Rename failed: ${err.message}`, "error");
    }
  }

  function updateSessionHeader() {
    $("activeSessionTitle").textContent = state.activeSession?.title || "New Chat";
    const summaryBtn = $("rollingSummaryBtn");
    if (state.activeSession?.rolling_summary) {
      summaryBtn.classList.remove("hidden");
    } else {
      summaryBtn.classList.add("hidden");
    }
  }

  function describeResearchStep(tool, args = {}) {
    if (tool === "search_documents") {
      return `Searched documents for "${args.query || ""}"`;
    }
    if (tool === "keyword_search") {
      return `Looked up exact phrase "${args.term || ""}"`;
    }
    if (tool === "get_document_outline") {
      return `Reviewed outline of ${displayFilename(args.source || "")}`;
    }
    if (tool === "read_document_pages") {
      const name = displayFilename(args.source || "");
      const sp = args.start_page || 1;
      const ep = args.end_page;
      const range = ep && ep !== sp ? `pages ${sp}–${ep}` : `page ${sp}`;
      return `Read ${range} of ${name}`;
    }
    if (tool === "list_documents") {
      return "Checked document library";
    }
    return "Checked documents";
  }

  function describeStepCount(tool, count) {
    if (tool === "read_document_pages") return `${count} ${count === 1 ? "page" : "pages"}`;
    if (tool === "get_document_outline") return `${count} ${count === 1 ? "section" : "sections"}`;
    if (tool === "list_documents") return `${count} ${count === 1 ? "file" : "files"}`;
    return `${count} ${count === 1 ? "match" : "matches"}`;
  }

  // --- Chat Rendering & Streaming ---
  function renderToolTraceHtml(toolCalls = []) {
    if (!toolCalls.length) return "";
    const stepsHtml = toolCalls
      .map((tc) => `
          <div class="tool-step">
            <div class="tool-args">${escapeHtml(describeResearchStep(tc.tool, tc.arguments))}</div>
            <span class="tool-count">${escapeHtml(describeStepCount(tc.tool, tc.result_count || 0))}</span>
          </div>`)
      .join("");
    return `
      <details class="tool-trace">
        <summary>
          <span>Research steps · ${toolCalls.length} ${toolCalls.length === 1 ? "step" : "steps"}</span>
        </summary>
        <div class="tool-trace-body">${stepsHtml}</div>
      </details>`;
  }

  function renderCitationsBarHtml(citations = [], sources = []) {
    const items = citations.length ? citations : (sources || []).slice(0, 6).map((s) => ({ ...s, verified: true }));
    if (!items.length) return "";
    return `
      <div class="citations-bar">
        ${items
          .map((c) => {
            const unv = c.verified === false ? " unverified" : "";
            const title = c.verified === false
              ? "Not found in retrieved pages — click to inspect document"
              : (c.snippet || "Open cited page");
            return `
              <button type="button" class="cite-card"
                data-cite-source="${escapeHtml(c.source)}"
                data-cite-page="${escapeHtml(c.page)}"
                data-cite-snippet="${escapeHtml(c.snippet || "")}"
                data-cite-verified="${String(c.verified !== false)}"
                data-cite-score="${c.score != null ? escapeHtml(c.score) : ""}"
                title="${escapeHtml(title)}">
                <span class="verify-dot${unv}"></span>
                <span class="cite-card-name">${escapeHtml(displayFilename(c.source))}</span>
                <span class="cite-card-page">p. ${escapeHtml(c.page)}</span>
              </button>`;
          })
          .join("")}
      </div>`;
  }

  function createAssistantMessageEl(content, meta = {}) {
    const wrapper = document.createElement("div");
    wrapper.className = "msg assistant";
    const citations = meta.citations || [];
    const sources = meta.sources || [];
    const toolCalls = meta.tool_calls || [];
    const stats = meta.citation_stats || null;

    let statsText = "";
    if (stats && stats.total_cited > 0) {
      statsText = `${stats.verified}/${stats.total_cited} citations verified`;
    } else if (sources.length > 0) {
      statsText = `${sources.length} retrieved passage(s)`;
    }

    wrapper.innerHTML = `
      ${renderToolTraceHtml(toolCalls)}
      <div class="msg-bubble prose">${renderAnswerHtml(content, citations)}</div>
      ${renderCitationsBarHtml(citations, sources)}
      ${statsText ? `<div class="msg-meta"><span>${escapeHtml(statsText)}</span></div>` : ""}
    `;
    return wrapper;
  }

  function renderChatFeed() {
    const feed = $("chatFeed");
    const messages = state.activeSession?.messages || [];
    if (!messages.length) {
      const hasDocs = state.documents.length > 0;
      const starters = hasDocs
        ? [
            "What is the central problem addressed by the indexed documents?",
            "Explain the proposed architecture or methodology step by step.",
            "What key assumptions and limitations are identified?",
            "List the most important concepts with supporting page citations.",
          ]
        : [];
      feed.innerHTML = `
        <div class="empty-state">
          <div class="empty-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="24" height="24">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
              <polyline points="14 2 14 8 20 8"></polyline>
              <line x1="8" y1="13" x2="16" y2="13"></line>
              <line x1="8" y1="17" x2="13" y2="17"></line>
            </svg>
          </div>
          <h2>${hasDocs ? "Ask anything about your documents" : "Upload your first document to begin"}</h2>
          <p>${
            hasDocs
              ? "Ask questions across your files and click any citation to jump straight to the exact page."
              : "Drag and drop your documents into the sidebar to get started."
          }</p>
          ${
            starters.length
              ? `<div class="starter-grid">${starters
                  .map((q) => `<button type="button" class="starter-card" data-starter="${escapeHtml(q)}">${escapeHtml(q)}</button>`)
                  .join("")}</div>`
              : `<button type="button" class="btn-primary" id="emptyUploadBtn">Upload Document</button>`
          }
        </div>`;
      const emptyUploadBtn = $("emptyUploadBtn");
      if (emptyUploadBtn) emptyUploadBtn.addEventListener("click", () => $("fileInput").click());
      return;
    }

    feed.innerHTML = "";
    for (const msg of messages) {
      if (msg.role === "user") {
        const el = document.createElement("div");
        el.className = "msg user";
        el.innerHTML = `<div class="msg-bubble">${escapeHtml(msg.content)}</div>`;
        feed.appendChild(el);
      } else {
        feed.appendChild(createAssistantMessageEl(msg.content, msg.metadata || {}));
      }
    }
    feed.scrollTop = feed.scrollHeight;
  }

  async function submitQuestion(questionText) {
    const question = questionText.trim();
    if (!question || state.streamController) return;

    if (!state.activeSessionId) {
      await createNewSession();
    }

    const feed = $("chatFeed");
    const emptyState = feed.querySelector(".empty-state");
    if (emptyState) emptyState.remove();

    // Render user bubble immediately
    const userEl = document.createElement("div");
    userEl.className = "msg user";
    userEl.innerHTML = `<div class="msg-bubble">${escapeHtml(question)}</div>`;
    feed.appendChild(userEl);

    // Render live streaming assistant placeholder
    const assistantEl = document.createElement("div");
    assistantEl.className = "msg assistant";
    assistantEl.innerHTML = `
      <details class="tool-trace hidden" open>
        <summary><span class="live-trace-title">Researching…</span></summary>
        <div class="tool-trace-body"></div>
      </details>
      <div class="msg-bubble prose">
        <div class="live-status"><span class="spinner"></span><span class="live-status-text">Thinking…</span></div>
      </div>
    `;
    feed.appendChild(assistantEl);
    feed.scrollTop = feed.scrollHeight;

    const traceDetails = assistantEl.querySelector(".tool-trace");
    const traceBody = assistantEl.querySelector(".tool-trace-body");
    const traceTitle = assistantEl.querySelector(".live-trace-title");
    const bubble = assistantEl.querySelector(".msg-bubble");

    const controller = new AbortController();
    state.streamController = controller;
    $("sendBtn").disabled = true;
    $("stopStreamBtn").classList.remove("hidden");

    const scopeSource = $("chatScopeSelect").value || null;
    const scopeWorkspace = $("chatWorkspaceSelect").value || null;
    let streamedText = "";
    const liveTools = [];

    try {
      const res = await fetch("/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          session_id: state.activeSessionId,
          source: scopeSource,
          workspace: scopeWorkspace,
        }),
        signal: controller.signal,
      });

      if (!res.ok) {
        let detail = `Request failed (${res.status})`;
        try {
          const errJson = await res.json();
          detail = errJson.detail || detail;
        } catch {}
        throw new Error(detail);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let boundary;
        while ((boundary = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, boundary).trim();
          buffer = buffer.slice(boundary + 2);
          if (!rawEvent.startsWith("data:")) continue;
          const payloadStr = rawEvent.slice(5).trim();
          if (!payloadStr) continue;

          let evt;
          try {
            evt = JSON.parse(payloadStr);
          } catch {
            continue;
          }

          if (evt.type === "status") {
            const st = bubble.querySelector(".live-status-text");
            if (st) st.textContent = evt.message;
          } else if (evt.type === "tool_start") {
            traceDetails.classList.remove("hidden");
            const stepEl = document.createElement("div");
            stepEl.className = "tool-step";
            const label = describeResearchStep(evt.tool, evt.arguments);
            stepEl.innerHTML = `
              <div class="tool-args">${escapeHtml(label)}</div>
              <span class="tool-count">working…</span>`;
            traceBody.appendChild(stepEl);
            traceTitle.textContent = label + "…";
            const st = bubble.querySelector(".live-status-text");
            if (st) st.textContent = label + "…";
            feed.scrollTop = feed.scrollHeight;
          } else if (evt.type === "tool_end") {
            liveTools.push(evt);
            const lastCount = traceBody.querySelector(".tool-step:last-child .tool-count");
            if (lastCount) {
              lastCount.textContent = describeStepCount(evt.tool, evt.result_count || 0);
            }
            traceTitle.textContent = `Research steps · ${liveTools.length} ${liveTools.length === 1 ? "step" : "steps"}`;
          } else if (evt.type === "token") {
            streamedText += evt.delta || "";
            bubble.innerHTML = renderAnswerHtml(streamedText, []);
            feed.scrollTop = feed.scrollHeight;
          } else if (evt.type === "done") {
            const finalData = evt.data || {};
            const finalEl = createAssistantMessageEl(finalData.answer || streamedText, finalData);
            assistantEl.replaceWith(finalEl);
            feed.scrollTop = feed.scrollHeight;

            if (finalData.session_id) {
              const refreshed = await apiJson(`/sessions/${encodeURIComponent(finalData.session_id)}`);
              state.activeSession = refreshed;
              updateSessionHeader();
              await refreshSessions();
            }
          } else if (evt.type === "error") {
            throw new Error(evt.detail || "Agent error");
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        bubble.innerHTML = `<p class="muted">Response stopped.</p>`;
      } else {
        bubble.innerHTML = `<p style="color:var(--danger)"><strong>Error:</strong> ${escapeHtml(err.message)}</p>`;
        showToast(err.message, "error");
      }
    } finally {
      state.streamController = null;
      $("sendBtn").disabled = false;
      $("stopStreamBtn").classList.add("hidden");
    }
  }

  // --- Side-by-Side Citation Viewer ---
  function openViewer({ source, page = 1, snippet = "", verified = null, score = null, mode = null }) {
    const resolvedDoc =
      state.documents.find((d) => d.stored_filename === source || d.doc_id === source || d.filename === source) ||
      state.documents.find((d) => displayFilename(d.stored_filename || d.filename).toLowerCase() === displayFilename(source).toLowerCase());

    const targetFilename = resolvedDoc ? (resolvedDoc.stored_filename || resolvedDoc.filename) : source;
    const isPdf = String(targetFilename).toLowerCase().endsWith(".pdf");

    state.viewerOpen = true;
    state.viewerDoc = targetFilename;
    state.viewerPage = Math.max(1, parseInt(page, 10) || 1);
    state.viewerTotalPages = resolvedDoc?.pages || Math.max(state.viewerPage, 1);
    state.viewerMode = mode || (isPdf ? "pdf" : "text");
    state.viewerCitation = snippet || verified !== null ? { snippet, verified, score } : null;

    $("appShell").classList.add("viewer-open");
    $("viewerPane").classList.remove("collapsed");
    renderDocuments();
    renderViewer();
  }

  function closeViewer() {
    state.viewerOpen = false;
    $("appShell").classList.remove("viewer-open");
    $("viewerPane").classList.add("collapsed");
    renderDocuments();
  }

  async function renderViewer() {
    if (!state.viewerDoc) return;
    const cleanName = displayFilename(state.viewerDoc);
    const ext = (cleanName.split(".").pop() || "DOC").toUpperCase();
    const isPdf = ext === "PDF";

    $("viewerExtBadge").textContent = ext;
    $("viewerDocName").textContent = cleanName;
    $("viewerPageInfo").textContent = `Page ${state.viewerPage} of ${state.viewerTotalPages}`;
    $("viewerPageInput").value = String(state.viewerPage);
    $("viewerPageInput").max = String(state.viewerTotalPages);
    $("viewerTotalPages").textContent = `/ ${state.viewerTotalPages}`;
    $("viewerPrevBtn").disabled = state.viewerPage <= 1;
    $("viewerNextBtn").disabled = state.viewerPage >= state.viewerTotalPages;

    $("viewerModePdfBtn").disabled = !isPdf;
    $("viewerModePdfBtn").classList.toggle("active", state.viewerMode === "pdf");
    $("viewerModeTextBtn").classList.toggle("active", state.viewerMode === "text");

    const banner = $("viewerCitationBanner");
    if (state.viewerCitation && (state.viewerCitation.snippet || state.viewerCitation.verified === false)) {
      banner.classList.remove("hidden");
      const pill = $("viewerVerifyPill");
      const isVerified = state.viewerCitation.verified !== false;
      pill.textContent = isVerified ? "Verified source" : "Unverified reference";
      pill.className = `verify-pill${isVerified ? "" : " unverified"}`;
      $("viewerScoreMeta").textContent = "";
      $("viewerSnippetText").textContent =
        state.viewerCitation.snippet || "This page reference was not matched in the source excerpts.";
    } else {
      banner.classList.add("hidden");
    }

    const body = $("viewerBody");
    if (state.viewerMode === "pdf" && isPdf) {
      const pdfUrl = `/documents/${encodeURIComponent(state.viewerDoc)}/file#page=${state.viewerPage}`;
      body.innerHTML = `<iframe class="viewer-pdf-frame" src="${pdfUrl}" title="${escapeHtml(cleanName)} page ${state.viewerPage}"></iframe>`;
      return;
    }

    body.innerHTML = `<div class="viewer-empty"><span class="spinner"></span> Loading page ${state.viewerPage}…</div>`;
    try {
      const data = await apiJson(
        `/documents/${encodeURIComponent(state.viewerDoc)}/pages?start_page=${state.viewerPage}&end_page=${state.viewerPage}`
      );
      if (data.total_pages) {
        state.viewerTotalPages = data.total_pages;
        $("viewerTotalPages").textContent = `/ ${data.total_pages}`;
        $("viewerPageInfo").textContent = `Page ${state.viewerPage} of ${data.total_pages}`;
        $("viewerNextBtn").disabled = state.viewerPage >= data.total_pages;
      }
      const pageObj = (data.pages || [])[0];
      if (!pageObj) {
        body.innerHTML = `<div class="viewer-empty">Page ${state.viewerPage} was not found in this document.</div>`;
        return;
      }
      let pageHtml = escapeHtml(pageObj.text);
      const snippet = (state.viewerCitation?.snippet || "").replace(/…$/, "").trim();
      if (snippet.length >= 20) {
        const probe = escapeHtml(snippet.slice(0, 60)).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const re = new RegExp(probe.replace(/\s+/g, "\\s+"), "i");
        pageHtml = pageHtml.replace(re, (m) => `<mark>${m}</mark>`);
      }
      body.innerHTML = `<div class="viewer-text-page">${pageHtml}</div>`;
    } catch (err) {
      body.innerHTML = `<div class="viewer-empty">Could not load page: ${escapeHtml(err.message)}</div>`;
    }
  }

  // --- Workflows ---
  function pagePillBtn(source, page) {
    return `<button type="button" class="inline-cite" data-cite-source="${escapeHtml(source)}" data-cite-page="${escapeHtml(page)}">p. ${escapeHtml(page)}</button>`;
  }

  function downloadBlob(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function runSummarize(e) {
    e.preventDefault();
    const source = $("sumDocSelect").value;
    if (!source) return showToast("Please upload and select a document.", "error");
    const btn = $("runSummarizeBtn");
    const out = $("summarizeResult");
    btn.disabled = true;
    out.innerHTML = `<div class="card"><div class="live-status"><span class="spinner"></span> Summarizing document…</div></div>`;

    try {
      const data = await apiJson("/workflows/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source,
          focus: $("sumFocus").value.trim() || null,
          max_pages: parseInt($("sumMaxPages").value, 10) || 10,
        }),
      });
      const points = (data.key_points || [])
        .map((kp) => `<li>${escapeHtml(kp.point)} ${pagePillBtn(data.source, kp.page)}</li>`)
        .join("");
      const lims = (data.limitations || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("");
      const kws = (data.keywords || []).map((k) => `<span class="tag-pill">${escapeHtml(k)}</span>`).join("");

      out.innerHTML = `
        <div class="card">
          <div class="result-header">
            <div>
              <h2>${escapeHtml(data.title || displayFilename(data.source))}</h2>
              <div class="muted">${escapeHtml(displayFilename(data.source))} · Analyzed ${(data.pages_analyzed || []).length} of ${data.total_pages || "?"} page(s)</div>
            </div>
            <div class="result-actions">
              <button type="button" class="btn-secondary btn-sm" id="copySumJsonBtn">Export JSON</button>
            </div>
          </div>
          <div class="kv-section">
            <h3>Executive Summary</h3>
            <p>${escapeHtml(data.executive_summary || "")}</p>
          </div>
          <div class="kv-section">
            <h3>Key Points</h3>
            <ul class="bullet-list">${points || "<li class='muted'>None extracted</li>"}</ul>
          </div>
          <div class="kv-section">
            <h3>Methodology / Approach</h3>
            <p>${escapeHtml(data.methodology_or_approach || "")}</p>
          </div>
          <div class="kv-section">
            <h3>Limitations</h3>
            <ul class="bullet-list">${lims || "<li class='muted'>None stated</li>"}</ul>
          </div>
          <div class="kv-section">
            <h3>Keywords</h3>
            <div class="tag-row">${kws}</div>
          </div>
        </div>`;
      $("copySumJsonBtn").addEventListener("click", () => {
        downloadBlob(JSON.stringify(data, null, 2), `${displayFilename(data.source)}_summary.json`, "application/json");
      });
    } catch (err) {
      out.innerHTML = `<div class="card" style="color:var(--danger)">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  }

  async function runCompare(e) {
    e.preventDefault();
    const sources = [...$("compareDocCheckboxes").querySelectorAll("input:checked")].map((i) => i.value);
    if (sources.length < 2 || sources.length > 4) {
      return showToast("Select between 2 and 4 documents to compare.", "error");
    }
    const criteria = $("compareCriteria")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    const btn = $("runCompareBtn");
    const out = $("compareResult");
    btn.disabled = true;
    out.innerHTML = `<div class="card"><div class="live-status"><span class="spinner"></span> Comparing ${sources.length} documents side by side…</div></div>`;

    try {
      const data = await apiJson("/workflows/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sources,
          topic: $("compareTopic").value.trim() || null,
          criteria,
        }),
      });
      const docs = data.sources || sources;
      const headCols = docs.map((s) => `<th>${escapeHtml(displayFilename(s))}</th>`).join("");
      const matrixRows = (data.comparison_matrix || [])
        .map((row) => {
          const entryMap = new Map();
          for (const ent of row.entries || []) {
            entryMap.set(ent.source, ent);
            entryMap.set(displayFilename(ent.source), ent);
          }
          const cells = docs
            .map((docName) => {
              const ent = entryMap.get(docName) || entryMap.get(displayFilename(docName));
              if (!ent) return `<td class="muted">—</td>`;
              return `<td>${escapeHtml(ent.summary)} ${pagePillBtn(docName, ent.page)}</td>`;
            })
            .join("");
          return `<tr><td><strong>${escapeHtml(row.dimension)}</strong></td>${cells}</tr>`;
        })
        .join("");

      out.innerHTML = `
        <div class="card">
          <div class="result-header">
            <h2>${escapeHtml(data.topic || "Document Comparison")}</h2>
            <button type="button" class="btn-secondary btn-sm" id="exportCompareBtn">Export JSON</button>
          </div>
          <div class="kv-section">
            <h3>Overview</h3>
            <p>${escapeHtml(data.overview || "")}</p>
          </div>
          <div class="kv-section">
            <h3>Comparison Matrix</h3>
            <div class="table-wrap">
              <table class="data-table">
                <thead><tr><th>Dimension</th>${headCols}</tr></thead>
                <tbody>${matrixRows}</tbody>
              </table>
            </div>
          </div>
          <div class="form-row kv-section">
            <div class="field">
              <h3>Similarities</h3>
              <ul class="bullet-list">${(data.similarities || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
            </div>
            <div class="field">
              <h3>Differences</h3>
              <ul class="bullet-list">${(data.differences || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
            </div>
          </div>
          <div class="kv-section">
            <h3>Key Takeaway</h3>
            <p>${escapeHtml(data.takeaway || "")}</p>
          </div>
        </div>`;
      $("exportCompareBtn").addEventListener("click", () => {
        downloadBlob(JSON.stringify(data, null, 2), "document_comparison.json", "application/json");
      });
    } catch (err) {
      out.innerHTML = `<div class="card" style="color:var(--danger)">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  }

  async function runExtract(e) {
    e.preventDefault();
    const source = $("extractDocSelect").value;
    if (!source) return showToast("Please upload and select a document.", "error");
    const instruction = $("extractInstruction").value.trim();
    const columns = $("extractColumns")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const startPage = $("extractStartPage").value ? parseInt($("extractStartPage").value, 10) : null;
    const endPage = $("extractEndPage").value ? parseInt($("extractEndPage").value, 10) : null;

    const btn = $("runExtractBtn");
    const out = $("extractResult");
    btn.disabled = true;
    out.innerHTML = `<div class="card"><div class="live-status"><span class="spinner"></span> Extracting structured table…</div></div>`;

    try {
      const data = await apiJson("/workflows/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source,
          instruction,
          columns,
          start_page: startPage,
          end_page: endPage,
        }),
      });
      state.lastExtractData = data;
      const cols = data.columns || [];
      const rows = data.rows || [];
      const thead = cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("") + "<th>Page</th>";
      const tbody = rows
        .map(
          (r) =>
            `<tr>${(r.values || []).map((v) => `<td>${escapeHtml(v)}</td>`).join("")}<td>${pagePillBtn(data.source, r.page)}</td></tr>`
        )
        .join("");

      out.innerHTML = `
        <div class="card">
          <div class="result-header">
            <div>
              <h2>${escapeHtml(data.title || "Extracted Table")}</h2>
              <div class="muted">${escapeHtml(displayFilename(data.source))} · ${rows.length} row(s)</div>
            </div>
            <div class="result-actions">
              <button type="button" class="btn-secondary btn-sm" id="exportCsvBtn">Export CSV</button>
              <button type="button" class="btn-secondary btn-sm" id="exportExtractJsonBtn">Export JSON</button>
            </div>
          </div>
          <div class="kv-section table-wrap">
            <table class="data-table">
              <thead><tr>${thead}</tr></thead>
              <tbody>${tbody || `<tr><td colspan="${cols.length + 1}" class="muted">No rows extracted.</td></tr>`}</tbody>
            </table>
          </div>
          ${data.notes ? `<div class="kv-section"><h3>Notes</h3><p class="muted">${escapeHtml(data.notes)}</p></div>` : ""}
        </div>`;

      $("exportCsvBtn").addEventListener("click", () => {
        const csvCell = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
        const header = [...cols, "Page"].map(csvCell).join(",");
        const bodyLines = rows.map((r) => [...(r.values || []), r.page].map(csvCell).join(","));
        downloadBlob([header, ...bodyLines].join("\n"), `${displayFilename(data.source)}_extracted.csv`, "text/csv;charset=utf-8");
      });
      $("exportExtractJsonBtn").addEventListener("click", () => {
        downloadBlob(JSON.stringify(data, null, 2), `${displayFilename(data.source)}_extracted.json`, "application/json");
      });
    } catch (err) {
      out.innerHTML = `<div class="card" style="color:var(--danger)">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  }

  // --- Search Explorer ---
  async function runDirectSearch(e) {
    e.preventDefault();
    const query = $("searchQueryInput").value.trim();
    if (!query) return;
    const out = $("searchResults");
    const btn = $("runSearchBtn");
    btn.disabled = true;
    out.innerHTML = `<div class="card"><div class="live-status"><span class="spinner"></span> Searching…</div></div>`;

    const tagList = ($("searchTagInput").value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    try {
      const data = await apiJson("/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mode: "hybrid",
          workspace: $("searchWorkspaceSelect").value || null,
          tags: tagList,
          source: $("searchDocSelect").value || null,
          top_k: parseInt($("searchTopK").value, 10) || 8,
        }),
      });
      const results = data.results || [];
      if (!results.length) {
        out.innerHTML = `<div class="card muted">No matching passages found.</div>`;
        return;
      }
      out.innerHTML = results
        .map((hit, idx) => {
          const sectionBadge = hit.section ? `<span class="tag-pill">§ ${escapeHtml(hit.section)}</span>` : "";
          return `
            <article class="search-hit">
              <div class="search-hit-head">
                <div>
                  <strong>#${idx + 1} · ${escapeHtml(displayFilename(hit.source))}</strong>
                  <span class="muted"> · Page ${escapeHtml(hit.page)}</span>
                </div>
                <div class="score-badges">
                  ${sectionBadge}
                  <button type="button" class="btn-secondary btn-xs"
                    data-cite-source="${escapeHtml(hit.source)}"
                    data-cite-page="${escapeHtml(hit.page)}"
                    data-cite-snippet="${escapeHtml(hit.text.slice(0, 260))}"
                    data-cite-verified="true">Open Page</button>
                </div>
              </div>
              <p class="search-hit-text">${escapeHtml(hit.text)}</p>
            </article>`;
        })
        .join("");
    } catch (err) {
      out.innerHTML = `<div class="card" style="color:var(--danger)">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  }

  // --- Navigation ---
  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".view-pane").forEach((pane) => {
      pane.classList.toggle("active", pane.id === `view-${viewName}`);
    });
  }

  function switchWorkflow(wfName) {
    state.workflow = wfName;
    document.querySelectorAll("#view-workflows .seg-btn").forEach((btn) => {
      const active = btn.dataset.workflow === wfName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".workflow-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `wf-${wfName}`);
    });
  }

  // --- Event Wiring ---
  function bindEvents() {
    $("themeToggleBtn").addEventListener("click", toggleTheme);

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll("#view-workflows .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchWorkflow(btn.dataset.workflow));
    });

    // Mobile sidebar toggle
    $("sidebarToggleBtn").addEventListener("click", () => {
      document.querySelector(".sidebar").classList.toggle("open");
    });

    // Drag & Drop upload
    const dropzone = $("dropzone");
    const fileInput = $("fileInput");
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      uploadFiles(fileInput.files);
      fileInput.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      uploadFiles(e.dataTransfer?.files);
    });

    // Sessions
    $("newSessionBtn").addEventListener("click", () => {
      createNewSession().catch((err) => showToast(err.message, "error"));
    });
    $("activeSessionTitle").addEventListener("click", handleRenameSession);

    $("rollingSummaryBtn").addEventListener("click", () => {
      $("summaryDialogBody").textContent = state.activeSession?.rolling_summary || "";
      $("summaryDialog").showModal();
    });
    $("closeSummaryDialogBtn").addEventListener("click", () => $("summaryDialog").close());

    // Delegated clicks for sidebar items, citations, starter prompts, extract presets
    document.addEventListener("click", (e) => {
      const editDocBtn = e.target.closest("[data-doc-edit]");
      if (editDocBtn) {
        e.stopPropagation();
        handleEditDocumentMetadata(editDocBtn.dataset.docEdit);
        return;
      }
      const delDocBtn = e.target.closest("[data-doc-delete]");
      if (delDocBtn) {
        e.stopPropagation();
        handleDeleteDocument(delDocBtn.dataset.docDelete);
        return;
      }
      const openDocEl = e.target.closest("[data-doc-open]");
      if (openDocEl) {
        openViewer({ source: openDocEl.dataset.docOpen, page: 1 });
        return;
      }
      const delSessBtn = e.target.closest("[data-session-delete]");
      if (delSessBtn) {
        e.stopPropagation();
        handleDeleteSession(delSessBtn.dataset.sessionDelete);
        return;
      }
      const openSessEl = e.target.closest("[data-session-open]");
      if (openSessEl) {
        selectSession(openSessEl.dataset.sessionOpen);
        return;
      }
      const citeBtn = e.target.closest("[data-cite-source]");
      if (citeBtn) {
        openViewer({
          source: citeBtn.dataset.citeSource,
          page: parseInt(citeBtn.dataset.citePage, 10) || 1,
          snippet: citeBtn.dataset.citeSnippet || "",
          verified: citeBtn.dataset.citeVerified === "false" ? false : citeBtn.dataset.citeVerified === "true" ? true : null,
          score: citeBtn.dataset.citeScore || null,
        });
        return;
      }
      const starterBtn = e.target.closest("[data-starter]");
      if (starterBtn) {
        $("questionInput").value = starterBtn.dataset.starter;
        submitQuestion(starterBtn.dataset.starter);
        $("questionInput").value = "";
        return;
      }
      const presetBtn = e.target.closest("[data-extract-preset]");
      if (presetBtn) {
        $("extractInstruction").value = presetBtn.dataset.extractPreset;
        $("extractColumns").value = presetBtn.dataset.extractCols || "";
      }
    });

    // Chat composer
    const qInput = $("questionInput");
    qInput.addEventListener("input", () => {
      qInput.style.height = "auto";
      qInput.style.height = `${Math.min(qInput.scrollHeight, 160)}px`;
    });
    qInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("chatForm").requestSubmit();
      }
    });
    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = qInput.value;
      qInput.value = "";
      qInput.style.height = "auto";
      submitQuestion(q);
    });
    $("stopStreamBtn").addEventListener("click", () => {
      if (state.streamController) state.streamController.abort();
    });

    // Viewer controls
    $("toggleViewerBtn").addEventListener("click", () => {
      if (state.viewerOpen) {
        closeViewer();
      } else if (state.viewerDoc) {
        openViewer({ source: state.viewerDoc, page: state.viewerPage });
      } else if (state.documents.length) {
        openViewer({ source: state.documents[0].stored_filename || state.documents[0].filename, page: 1 });
      } else {
        showToast("Upload a document first to open the viewer.", "info");
      }
    });
    $("closeViewerBtn").addEventListener("click", closeViewer);
    $("viewerPrevBtn").addEventListener("click", () => {
      if (state.viewerPage > 1) {
        state.viewerPage--;
        renderViewer();
      }
    });
    $("viewerNextBtn").addEventListener("click", () => {
      if (state.viewerPage < state.viewerTotalPages) {
        state.viewerPage++;
        renderViewer();
      }
    });
    $("viewerPageInput").addEventListener("change", () => {
      const p = Math.max(1, Math.min(state.viewerTotalPages, parseInt($("viewerPageInput").value, 10) || 1));
      state.viewerPage = p;
      renderViewer();
    });
    $("viewerModePdfBtn").addEventListener("click", () => {
      state.viewerMode = "pdf";
      renderViewer();
    });
    $("viewerModeTextBtn").addEventListener("click", () => {
      state.viewerMode = "text";
      renderViewer();
    });

    // Workflow & search forms
    $("summarizeForm").addEventListener("submit", runSummarize);
    $("compareForm").addEventListener("submit", runCompare);
    $("extractForm").addEventListener("submit", runExtract);
    $("searchForm").addEventListener("submit", runDirectSearch);
  }

  // --- Bootstrap ---
  async function init() {
    initTheme();
    bindEvents();
    await Promise.all([refreshHealth(), refreshDocuments(), refreshSessions()]);

    const savedSessionId = localStorage.getItem("docintel_active_session");
    if (savedSessionId && state.sessions.some((s) => s.id === savedSessionId)) {
      await selectSession(savedSessionId);
    } else if (state.sessions.length) {
      await selectSession(state.sessions[0].id);
    } else {
      updateSessionHeader();
      renderChatFeed();
    }
  }

  init();
})();
