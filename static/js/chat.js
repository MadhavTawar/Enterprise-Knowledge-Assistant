document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chatForm');
    const messageInput = document.getElementById('messageInput');
    const chatMessages = document.getElementById('chatMessages');
    const sendBtn = document.getElementById('sendBtn');
    const newChatBtn = document.getElementById('newChatBtn');
    const voiceBtn = document.getElementById('voiceBtn');
    const docFilter = document.getElementById('docFilter');
    const sessionIdInput = document.getElementById('sessionId');

    let sessionId = sessionIdInput.value;
    let isLoading = false;

    loadDocuments();
    loadHistory();

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const message = messageInput.value.trim();
        if (!message || isLoading) return;
        await sendMessage(message);
        messageInput.value = '';
        autoResize();
    });

    messageInput.addEventListener('input', autoResize);
    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            chatForm.dispatchEvent(new Event('submit'));
        }
    });

    document.querySelectorAll('.suggestion-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            messageInput.value = chip.textContent;
            chatForm.dispatchEvent(new Event('submit'));
        });
    });

    newChatBtn.addEventListener('click', async () => {
        const res = await fetch('/api/chat/new', { method: 'POST' });
        const data = await res.json();
        sessionId = data.session_id;
        sessionIdInput.value = sessionId;
        chatMessages.innerHTML = `
            <div class="welcome-message text-center py-5">
                <i class="bi bi-chat-square-text welcome-icon d-block"></i>
                <h4>What would you like to know?</h4>
                <p class="text-muted small">Search policies, procedures, and internal docs.</p>
            </div>`;
    });

    if (voiceBtn && ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)) {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        const recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;

        voiceBtn.addEventListener('click', () => {
            if (voiceBtn.classList.contains('listening')) {
                recognition.stop();
                return;
            }
            recognition.start();
            voiceBtn.classList.add('listening');
        });

        recognition.onresult = (event) => {
            messageInput.value = event.results[0][0].transcript;
            autoResize();
        };

        recognition.onend = () => voiceBtn.classList.remove('listening');
        recognition.onerror = () => voiceBtn.classList.remove('listening');
    } else if (voiceBtn) {
        voiceBtn.style.display = 'none';
    }

    async function loadDocuments() {
        try {
            const res = await fetch('/api/documents');
            const docs = await res.json();
            docs.forEach(doc => {
                const option = document.createElement('option');
                option.value = doc.id;
                option.textContent = doc.original_name;
                docFilter.appendChild(option);
            });
        } catch (err) {
            console.error('Failed to load documents:', err);
        }
    }

    async function loadHistory() {
        try {
            const res = await fetch(`/api/chat/history?session_id=${sessionId}`);
            const messages = await res.json();
            if (messages.length > 0) {
                chatMessages.innerHTML = '';
                messages.forEach(msg => appendMessage(msg));
            }
        } catch (err) {
            console.error('Failed to load history:', err);
        }
    }

    async function sendMessage(message) {
        isLoading = true;
        sendBtn.disabled = true;
        appendMessage({ role: 'user', content: message });
        showTyping();

        const selectedDocs = Array.from(docFilter.selectedOptions)
            .map(o => parseInt(o.value))
            .filter(id => !isNaN(id));

        try {
            const res = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message,
                    session_id: sessionId,
                    document_ids: selectedDocs.length > 0 ? selectedDocs : null,
                }),
            });

            const data = await res.json();
            removeTyping();

            if (data.error) {
                appendMessage({ role: 'assistant', content: `Error: ${data.error}` });
            } else {
                appendMessage({
                    role: 'assistant',
                    content: data.answer,
                    sources: data.sources,
                    confidence: data.confidence,
                    id: data.message_id,
                    not_found: data.not_found,
                });
            }
        } catch (err) {
            removeTyping();
            appendMessage({ role: 'assistant', content: 'Failed to connect to the server.' });
        }

        isLoading = false;
        sendBtn.disabled = false;
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function appendMessage(msg) {
        const welcome = chatMessages.querySelector('.welcome-message');
        if (welcome) welcome.remove();

        const div = document.createElement('div');
        div.className = `chat-message ${msg.role}`;

        let html = `<div class="message-bubble">${escapeHtml(msg.content)}</div>`;

        if (msg.role === 'assistant' && msg.sources && msg.sources.length > 0) {
            html += '<div class="source-citations"><strong>Sources</strong>';
            msg.sources.forEach(src => {
                const confClass = src.confidence >= 70 ? 'eka-badge-success' : src.confidence >= 50 ? 'eka-badge-warn' : 'eka-badge-danger';
                html += `<div class="source-item">
                    <div class="d-flex justify-content-between align-items-center">
                        <span class="small">${escapeHtml(src.filename)}</span>
                        <span class="eka-badge ${confClass} confidence-badge">${src.confidence}%</span>
                    </div>
                    <small class="text-muted d-block mt-1">${escapeHtml(src.excerpt)}</small>
                </div>`;
            });
            html += '</div>';
        }

        if (msg.role === 'assistant' && msg.confidence !== undefined && msg.confidence !== null) {
            html += `<div class="message-meta">Confidence: ${msg.confidence}%</div>`;
        }

        if (msg.role === 'assistant' && msg.id) {
            html += `<div class="feedback-buttons">
                <button class="eka-icon-btn me-1" onclick="submitFeedback(${msg.id}, 1)" title="Helpful">
                    <i class="bi bi-hand-thumbs-up"></i>
                </button>
                <button class="eka-icon-btn" onclick="submitFeedback(${msg.id}, -1)" title="Not helpful">
                    <i class="bi bi-hand-thumbs-down"></i>
                </button>
            </div>`;
        }

        div.innerHTML = html;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showTyping() {
        const div = document.createElement('div');
        div.className = 'chat-message assistant';
        div.id = 'typingIndicator';
        div.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function removeTyping() {
        const el = document.getElementById('typingIndicator');
        if (el) el.remove();
    }

    function autoResize() {
        messageInput.style.height = 'auto';
        messageInput.style.height = Math.min(messageInput.scrollHeight, 120) + 'px';
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    window.submitFeedback = async (messageId, rating) => {
        try {
            await fetch('/api/feedback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message_id: messageId, rating }),
            });
        } catch (err) {
            console.error('Feedback failed:', err);
        }
    };
});
