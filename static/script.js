/**
 * College Enquiry Chatbot - Client JavaScript
 * Handles user interactions, suggestions, API communication, and chat rendering.
 */

document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const chatForm = document.getElementById("chatForm");
    const userInput = document.getElementById("userInput");
    const chatBody = document.getElementById("chatBody");
    const typingIndicator = document.getElementById("typingIndicator");
    const clearChatBtn = document.getElementById("clearChatBtn");
    const clearInputBtn = document.getElementById("clearInputBtn");
    const suggestionsContainer = document.getElementById("suggestionsContainer");
    const initialTimeEl = document.getElementById("initialTime");

    // Set initial timestamp
    if (initialTimeEl) {
        initialTimeEl.textContent = formatCurrentTime();
    }

    // Input clear button toggle
    userInput.addEventListener("input", () => {
        if (userInput.value.trim().length > 0) {
            clearInputBtn.style.display = "block";
        } else {
            clearInputBtn.style.display = "none";
        }
    });

    clearInputBtn.addEventListener("click", () => {
        userInput.value = "";
        clearInputBtn.style.display = "none";
        userInput.focus();
    });

    // Handle suggested topic chip clicks
    if (suggestionsContainer) {
        suggestionsContainer.addEventListener("click", (e) => {
            const chip = e.target.closest(".chip");
            if (chip) {
                const query = chip.getAttribute("data-query");
                if (query) {
                    userInput.value = query;
                    sendMessage(query);
                }
            }
        });
    }

    // Handle College Dropdown Selection Change
    const collegeSelect = document.getElementById("collegeSelect");
    if (collegeSelect) {
        collegeSelect.addEventListener("change", () => {
            const selectedVal = collegeSelect.value;
            const collegeQueries = {
                "all": "List all colleges",
                "aiet": "Tell me about Apex Institute of Engineering and Technology",
                "zcmt": "Tell me about Zenith College of Management and Technology",
                "piphs": "Tell me about Pioneer Institute of Pharmacy and Health Sciences",
                "hcacs": "Tell me about Horizon College of Arts Commerce and Science",
                "agla": "Tell me about Apex Global Law Academy"
            };
            const query = collegeQueries[selectedVal] || "List all colleges";
            sendMessage(query);
        });
    }

    // Handle Clear Chat
    clearChatBtn.addEventListener("click", () => {
        if (confirm("Are you sure you want to clear the chat conversation?")) {
            resetChat();
        }
    });

    // Handle Form Submission (Enter Key / Send Button)
    chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const message = userInput.value.trim();
        if (!message) return;
        sendMessage(message);
    });

    /**
     * Sends a message to the backend API and renders the response
     */
    async function sendMessage(message) {
        // Render user message bubble
        appendMessage({
            sender: "user",
            text: message,
            time: formatCurrentTime()
        });

        // Clear input box
        userInput.value = "";
        clearInputBtn.style.display = "none";
        userInput.focus();

        // Show typing indicator
        showTyping(true);
        scrollToBottom();

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ message: message })
            });

            if (!response.ok) {
                throw new Error(`Server returned HTTP ${response.status}`);
            }

            const data = await response.json();

            // Simulate slight natural typing latency (250ms)
            setTimeout(() => {
                showTyping(false);
                appendMessage({
                    sender: "bot",
                    text: data.answer,
                    category: data.category || "General",
                    confidence: data.confidence,
                    matchedQuestion: data.matched_question,
                    time: formatCurrentTime()
                });
                scrollToBottom();
            }, 250);

        } catch (error) {
            console.error("Chat API Error:", error);
            showTyping(false);
            appendMessage({
                sender: "bot",
                text: "⚠️ Sorry, I encountered a temporary connection issue. Please make sure the server is running and try again.",
                category: "Error",
                confidence: 0,
                time: formatCurrentTime()
            });
            scrollToBottom();
        }
    }

    /**
     * Appends a message bubble to the chat container
     */
    function appendMessage({ sender, text, category, confidence, time }) {
        const isUser = sender === "user";
        const wrapper = document.createElement("div");
        wrapper.className = `message-wrapper ${isUser ? "user-message-wrapper" : "bot-message-wrapper"}`;

        // Avatar
        const avatar = document.createElement("div");
        avatar.className = isUser ? "user-avatar" : "bot-avatar";
        avatar.textContent = isUser ? "👤" : "🤖";
        wrapper.appendChild(avatar);

        // Content Area
        const contentDiv = document.createElement("div");
        contentDiv.className = "message-content";

        // Bubble
        const bubble = document.createElement("div");
        bubble.className = `message-bubble ${isUser ? "user-bubble" : "bot-bubble"}`;

        // Format formatted text (split line breaks into paragraphs)
        const paragraphs = text.split("\n").filter(p => p.trim() !== "");
        paragraphs.forEach(p => {
            const pElem = document.createElement("p");
            pElem.textContent = p;
            bubble.appendChild(pElem);
        });

        contentDiv.appendChild(bubble);

        // Meta (Timestamp, Category, Confidence)
        const meta = document.createElement("div");
        meta.className = "message-meta";

        if (!isUser && category && category !== "Error") {
            const categoryTag = document.createElement("span");
            categoryTag.className = "category-tag";
            categoryTag.textContent = category;
            meta.appendChild(categoryTag);

            if (typeof confidence === "number" && confidence > 0) {
                const confPercent = Math.round(confidence * 100);
                const confBadge = document.createElement("span");
                confBadge.className = `confidence-badge ${confPercent < 40 ? "low" : ""}`;
                confBadge.textContent = `${confPercent}% match`;
                meta.appendChild(confBadge);
            }
        }

        const timeSpan = document.createElement("span");
        timeSpan.className = "message-time";
        timeSpan.textContent = time;
        meta.appendChild(timeSpan);

        contentDiv.appendChild(meta);
        wrapper.appendChild(contentDiv);

        chatBody.appendChild(wrapper);
    }

    /**
     * Toggles typing indicator visibility
     */
    function showTyping(visible) {
        typingIndicator.style.display = visible ? "flex" : "none";
    }

    /**
     * Smoothly scrolls chat window to bottom
     */
    function scrollToBottom() {
        chatBody.scrollTop = chatBody.scrollHeight;
    }

    /**
     * Formats current time into HH:MM AM/PM
     */
    function formatCurrentTime() {
        const now = new Date();
        return now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }

    /**
     * Resets the chat interface to default state
     */
    function resetChat() {
        chatBody.innerHTML = `
            <div class="message-wrapper bot-message-wrapper">
                <div class="bot-avatar">🤖</div>
                <div class="message-content">
                    <div class="message-bubble bot-bubble">
                        <p>👋 <strong>Welcome to Apex Institute's AI Enquiry Assistant!</strong></p>
                        <p>Chat history cleared. How can I assist you with college information today?</p>
                        <p class="bubble-prompt">Click any quick topic above or type your question below!</p>
                    </div>
                    <div class="message-meta">
                        <span class="category-tag">System</span>
                        <span class="message-time">${formatCurrentTime()}</span>
                    </div>
                </div>
            </div>
        `;
        userInput.value = "";
        clearInputBtn.style.display = "none";
        userInput.focus();
    }
});
