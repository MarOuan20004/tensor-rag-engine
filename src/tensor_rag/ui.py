"""Interface Web interactive moderne pour tester TensorRAG-Engine en direct."""

CHAT_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TensorRAG-Engine — Live Chat & Re-ranking Inspector</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0e17;
            --bg-secondary: #111827;
            --bg-card: rgba(17, 24, 39, 0.75);
            --bg-glass: rgba(31, 41, 55, 0.5);
            --border-glass: rgba(255, 255, 255, 0.08);
            --accent-primary: #8b5cf6;
            --accent-secondary: #06b6d4;
            --accent-gradient: linear-gradient(135deg, #8b5cf6, #3b82f6, #06b6d4);
            --text-primary: #f3f4f6;
            --text-secondary: #9ca3af;
            --text-muted: #6b7280;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --radius-lg: 16px;
            --radius-md: 10px;
            --radius-sm: 6px;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 15% 15%, rgba(139, 92, 246, 0.12) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(6, 182, 212, 0.12) 0%, transparent 40%);
        }

        header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 16px 32px;
            background: rgba(10, 14, 23, 0.85);
            backdrop-filter: blur(16px);
            border-bottom: 1px solid var(--border-glass);
            position: sticky;
            top: 0;
            z-index: 50;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .logo-icon {
            width: 36px;
            height: 36px;
            background: var(--accent-gradient);
            border-radius: var(--radius-md);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 18px;
            box-shadow: 0 4px 14px rgba(139, 92, 246, 0.4);
        }

        .brand h1 {
            font-size: 18px;
            font-weight: 700;
            background: linear-gradient(90deg, #fff, #cbd5e1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .brand .badge {
            font-size: 11px;
            padding: 3px 8px;
            border-radius: 999px;
            background: rgba(139, 92, 246, 0.2);
            color: #c4b5fd;
            border: 1px solid rgba(139, 92, 246, 0.3);
            font-family: 'JetBrains Mono', monospace;
        }

        .header-status {
            display: flex;
            align-items: center;
            gap: 16px;
            font-size: 13px;
        }

        .status-pill {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 6px 14px;
            background: var(--bg-glass);
            border: 1px solid var(--border-glass);
            border-radius: 999px;
            font-size: 12px;
            font-family: 'JetBrains Mono', monospace;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--success);
            box-shadow: 0 0 8px var(--success);
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.6; transform: scale(1.1); }
        }

        .container {
            max-width: 1100px;
            width: 100%;
            margin: 0 auto;
            padding: 24px 20px;
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        .chat-box {
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 16px;
            overflow-y: auto;
            max-height: calc(100vh - 280px);
            padding-right: 8px;
        }

        .message {
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-width: 90%;
            animation: fadeIn 0.25s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message.user {
            align-self: flex-end;
        }

        .message.user .bubble {
            background: linear-gradient(135deg, #7c3aed, #4f46e5);
            color: #fff;
            border-bottom-right-radius: 4px;
        }

        .message.assistant {
            align-self: flex-start;
        }

        .message.assistant .bubble {
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-glass);
            border-bottom-left-radius: 4px;
        }

        .bubble {
            padding: 16px 20px;
            border-radius: var(--radius-lg);
            font-size: 15px;
            line-height: 1.6;
            white-space: pre-wrap;
            word-break: break-word;
        }

        .latency-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 11px;
            font-family: 'JetBrains Mono', monospace;
            padding: 8px 12px;
            background: rgba(0, 0, 0, 0.35);
            border-radius: var(--radius-sm);
            border: 1px solid var(--border-glass);
            color: var(--text-secondary);
        }

        .latency-tag {
            color: #a78bfa;
            font-weight: 600;
        }

        .latency-ttft {
            color: var(--accent-secondary);
            font-weight: 700;
        }

        .citations-container {
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-top: 4px;
        }

        .citations-header {
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .citations-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 10px;
        }

        .citation-card {
            background: rgba(31, 41, 55, 0.4);
            border: 1px solid var(--border-glass);
            border-radius: var(--radius-md);
            padding: 12px;
            font-size: 12px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            transition: all 0.2s ease;
        }

        .citation-card:hover {
            border-color: rgba(139, 92, 246, 0.4);
            background: rgba(31, 41, 55, 0.65);
            transform: translateY(-2px);
        }

        .citation-badge {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .doc-tag {
            background: rgba(139, 92, 246, 0.25);
            color: #ddd6fe;
            padding: 2px 8px;
            border-radius: 999px;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
        }

        .score-tag {
            color: var(--accent-secondary);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
        }

        .citation-title {
            font-weight: 600;
            color: #f9fafb;
        }

        .citation-excerpt {
            color: var(--text-secondary);
            font-size: 11px;
            line-height: 1.4;
            max-height: 52px;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .suggestion-bar {
            display: flex;
            gap: 8px;
            overflow-x: auto;
            padding-bottom: 4px;
        }

        .chip {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            color: var(--text-secondary);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 12px;
            cursor: pointer;
            white-space: nowrap;
            transition: all 0.15s ease;
        }

        .chip:hover {
            background: rgba(139, 92, 246, 0.15);
            color: #e0e7ff;
            border-color: rgba(139, 92, 246, 0.35);
        }

        .input-bar {
            display: flex;
            gap: 12px;
            background: var(--bg-secondary);
            border: 1px solid var(--border-glass);
            border-radius: var(--radius-lg);
            padding: 8px 12px 8px 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }

        .input-bar:focus-within {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.25);
        }

        .input-bar input {
            flex: 1;
            background: transparent;
            border: none;
            outline: none;
            color: #fff;
            font-size: 15px;
            font-family: inherit;
        }

        .input-bar button {
            background: var(--accent-gradient);
            color: #fff;
            border: none;
            padding: 10px 22px;
            border-radius: var(--radius-md);
            font-weight: 600;
            font-size: 14px;
            cursor: pointer;
            transition: opacity 0.15s ease, transform 0.1s ease;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .input-bar button:hover:not(:disabled) {
            opacity: 0.95;
            transform: translateY(-1px);
        }

        .input-bar button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .cursor {
            display: inline-block;
            width: 7px;
            height: 16px;
            background: var(--accent-secondary);
            margin-left: 4px;
            vertical-align: middle;
            animation: blink 0.8s infinite;
        }

        @keyframes blink {
            0%, 50% { opacity: 1; }
            51%, 100% { opacity: 0; }
        }
    </style>
</head>
<body>
    <header>
        <div class="brand">
            <div class="logo-icon">⚡</div>
            <div>
                <h1>TensorRAG-Engine</h1>
            </div>
            <span class="badge">v1.0 INT8</span>
        </div>
        <div class="header-status">
            <div class="status-pill">
                <span class="status-dot"></span>
                <span id="backend-label">ONNX INT8 • Qdrant RRF</span>
            </div>
            <a href="/docs" target="_blank" style="color: var(--text-secondary); text-decoration: none; font-size: 13px;">API Docs ↗</a>
        </div>
    </header>

    <div class="container">
        <div class="chat-box" id="chat-box">
            <div class="message assistant">
                <div class="bubble">
Hello! Welcome to <strong>TensorRAG-Engine v1.0</strong>.
I combine hybrid search in <strong>Qdrant (Dense BGE-Small + Sparse BM25 RRF)</strong> and <strong>ONNX Runtime INT8 Cross-Encoder</strong> re-ranking on CPU.

Ask any technical question or select an example prompt below!
                </div>
            </div>
        </div>

        <div class="suggestion-bar">
            <div class="chip" onclick="askQuestion(this.innerText)">How does Qdrant Reciprocal Rank Fusion combine dense and sparse BM25 scores?</div>
            <div class="chip" onclick="askQuestion(this.innerText)">Why execute ONNX Runtime session.run inside a ThreadPoolExecutor in FastAPI?</div>
            <div class="chip" onclick="askQuestion(this.innerText)">How does INT8 dynamic quantization reduce P95 latency on Cross-Encoder models?</div>
            <div class="chip" onclick="askQuestion(this.innerText)">What is the optimal intra_op_num_threads setting for ONNX Runtime on CPU?</div>
        </div>

        <div class="input-bar">
            <input type="text" id="query-input" placeholder="Ask a technical question..." autocomplete="off">
            <button id="send-btn" onclick="submitQuery()">
                <span>Send</span>
                <span>→</span>
            </button>
        </div>
    </div>

    <script>
        const chatBox = document.getElementById('chat-box');
        const queryInput = document.getElementById('query-input');
        const sendBtn = document.getElementById('send-btn');

        queryInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                submitQuery();
            }
        });

        function askQuestion(text) {
            queryInput.value = text;
            submitQuery();
        }

        async function submitQuery() {
            const query = queryInput.value.trim();
            if (!query) return;

            queryInput.value = '';
            queryInput.disabled = true;
            sendBtn.disabled = true;

            // User Message
            const userMsg = document.createElement('div');
            userMsg.className = 'message user';
            userMsg.innerHTML = `<div class="bubble">${escapeHtml(query)}</div>`;
            chatBox.appendChild(userMsg);

            // Assistant Streaming Message
            const assistantMsg = document.createElement('div');
            assistantMsg.className = 'message assistant';
            
            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            bubble.innerHTML = '<span class="cursor"></span>';
            assistantMsg.appendChild(bubble);

            const metaContainer = document.createElement('div');
            assistantMsg.appendChild(metaContainer);

            chatBox.appendChild(assistantMsg);
            chatBox.scrollTop = chatBox.scrollHeight;

            let fullAnswer = '';

            try {
                const response = await fetch('/v1/query/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        query: query,
                        retrieval_mode: 'hybrid_rrf',
                        candidates_k: 30,
                        top_k: 4,
                        generate_answer: true
                    })
                });

                if (!response.ok) {
                    throw new Error(`Erreur HTTP ${response.status}`);
                }

                const reader = response.body.getReader();
                const decoder = new TextDecoder('utf-8');
                let buffer = '';

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\\n');
                    buffer = lines.pop() || '';

                    let currentEvent = '';
                    for (const line of lines) {
                        if (line.startsWith('event:')) {
                            currentEvent = line.substring(6).trim();
                        } else if (line.startsWith('data:')) {
                            const dataStr = line.substring(5).trim();
                            if (!dataStr) continue;
                            const payload = JSON.parse(dataStr);

                            if (currentEvent === 'citations') {
                                renderCitationsAndLatency(payload, metaContainer);
                            } else if (currentEvent === 'token') {
                                fullAnswer += payload.token;
                                bubble.innerHTML = escapeHtml(fullAnswer) + '<span class="cursor"></span>';
                                chatBox.scrollTop = chatBox.scrollHeight;
                            } else if (currentEvent === 'done') {
                                bubble.innerHTML = escapeHtml(fullAnswer);
                                if (payload.latency_breakdown) {
                                    updateFinalLatency(payload, metaContainer);
                                }
                            }
                        }
                    }
                }
                bubble.innerHTML = escapeHtml(fullAnswer || 'No response generated.');
            } catch (err) {
                bubble.innerHTML = `<span style="color: var(--danger)">Error: ${escapeHtml(err.message)}</span>`;
            } finally {
                queryInput.disabled = false;
                sendBtn.disabled = false;
                queryInput.focus();
                chatBox.scrollTop = chatBox.scrollHeight;
            }
        }

        function renderCitationsAndLatency(payload, container) {
            const bd = payload.latency_breakdown || {};
            const citations = payload.citations || [];

            let cardsHtml = '';
            for (const c of citations) {
                cardsHtml += `
                    <div class="citation-card">
                        <div class="citation-badge">
                            <span class="doc-tag">${escapeHtml(c.citation_id)} : ${escapeHtml(c.doc_id)}</span>
                            <span class="score-tag">Score: ${c.rerank_score.toFixed(2)} (Δrank: ${c.rank_delta >= 0 ? '+' : ''}${c.rank_delta})</span>
                        </div>
                        <div class="citation-title">${escapeHtml(c.title || 'Technical Passage')}</div>
                        <div class="citation-excerpt">${escapeHtml(c.excerpt)}</div>
                    </div>
                `;
            }

            container.innerHTML = `
                <div class="latency-bar" id="latency-bar">
                    <span>⚡ <strong class="latency-ttft">Retrieval TTFT: ${payload.retrieval_ttft_ms.toFixed(1)} ms</strong></span>
                    <span>• Embedding: <span class="latency-tag">${(bd.embedding_ms || 0).toFixed(1)} ms</span></span>
                    <span>• Qdrant Hybrid: <span class="latency-tag">${(bd.qdrant_hybrid_ms || 0).toFixed(1)} ms</span></span>
                    <span>• ONNX INT8 Rerank: <span class="latency-tag">${(bd.rerank_ms || 0).toFixed(1)} ms</span></span>
                </div>
                <div class="citations-container">
                    <div class="citations-header">📚 Verified Citations (${citations.length} documents ranked by Cross-Encoder):</div>
                    <div class="citations-grid">${cardsHtml}</div>
                </div>
            `;
        }

        function updateFinalLatency(payload, container) {
            const bar = container.querySelector('#latency-bar');
            if (bar && payload.latency_breakdown) {
                const bd = payload.latency_breakdown;
                bar.innerHTML += `<span>• Generation: <span class="latency-tag">${bd.generation_ms.toFixed(1)} ms</span></span><span>• <strong>Total: ${bd.total_ms.toFixed(1)} ms</strong></span>`;
            }
        }

        function escapeHtml(text) {
            if (!text) return '';
            const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
            return text.replace(/[&<>"']/g, (m) => map[m]);
        }
    </script>
</body>
</html>
"""
