(() => {
    const root = document.querySelector("[data-games-root]");
    if (!root) {
        return;
    }

    const saveUrl = root.dataset.saveUrl;
    const saveStatus = root.querySelector("[data-save-status]");
    const resultNode = root.querySelector("[data-game-result]");

    function getCsrfToken() {
        const value = document.cookie
            .split(";")
            .map((part) => part.trim())
            .find((part) => part.startsWith("csrftoken="));
        return value ? decodeURIComponent(value.split("=")[1]) : "";
    }

    function setSaveStatus(message, kind = "") {
        saveStatus.textContent = message;
        saveStatus.dataset.kind = kind;
    }

    function showResult(title, detail, score, kind) {
        resultNode.innerHTML = `
            <div>
                <strong>${title}</strong>
                <span>${detail}</span>
            </div>
            <span class="nf-game-result__score">${score}</span>
        `;
        resultNode.dataset.kind = kind;
        resultNode.classList.remove("hidden");
    }

    function clearResult() {
        resultNode.classList.add("hidden");
        resultNode.innerHTML = "";
        resultNode.dataset.kind = "";
        setSaveStatus("Ready");
    }

    async function saveResult(payload) {
        setSaveStatus("Saving...", "pending");
        const response = await fetch(saveUrl, {
            method: "POST",
            headers: {
                "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                "X-CSRFToken": getCsrfToken(),
                "X-Requested-With": "XMLHttpRequest",
            },
            body: new URLSearchParams(payload).toString(),
        });

        let body = null;
        try {
            body = await response.json();
        } catch (_error) {
            body = null;
        }
        if (!response.ok || !body || !body.ok) {
            throw new Error("This round could not be saved.");
        }
        setSaveStatus("Progress saved", "success");
        return body.result;
    }

    function persistResult(payload) {
        saveResult(payload).catch(() => {
            setSaveStatus("Not saved - retry with a new round", "error");
        });
    }

    function shuffle(list) {
        const items = [...list];
        for (let index = items.length - 1; index > 0; index -= 1) {
            const swapIndex = Math.floor(Math.random() * (index + 1));
            [items[index], items[swapIndex]] = [items[swapIndex], items[index]];
        }
        return items;
    }

    const matchGrid = root.querySelector("[data-match-grid]");
    if (matchGrid) {
        const symbols = [
            { id: "sun", icon: "fa-sun", label: "Sun" },
            { id: "leaf", icon: "fa-leaf", label: "Leaf" },
            { id: "heart", icon: "fa-heart", label: "Heart" },
            { id: "star", icon: "fa-star", label: "Star" },
            { id: "moon", icon: "fa-moon", label: "Moon" },
            { id: "cloud", icon: "fa-cloud", label: "Cloud" },
            { id: "bell", icon: "fa-bell", label: "Bell" },
            { id: "home", icon: "fa-house", label: "Home" },
        ];
        const status = root.querySelector("[data-match-status]");
        const pairsNode = root.querySelector("[data-match-pairs]");
        const turnsNode = root.querySelector("[data-match-turns]");
        const progressNode = root.querySelector("[data-match-progress]");
        const resetButton = root.querySelector("[data-match-reset]");
        let cards = [];
        let flipped = [];
        let matchedPairs = 0;
        let turns = 0;
        let boardLocked = false;
        let completed = false;
        let resolutionTimer = null;

        function updateMatchProgress() {
            pairsNode.textContent = `${matchedPairs} / ${symbols.length}`;
            turnsNode.textContent = String(turns);
            progressNode.style.width = `${(matchedPairs / symbols.length) * 100}%`;
        }

        function renderCards() {
            matchGrid.innerHTML = cards.map((card, index) => {
                const isVisible = flipped.includes(index) || card.matched;
                return `
                    <button
                        aria-label="${isVisible ? card.label : "Hidden card"}"
                        aria-pressed="${isVisible}"
                        class="game-memory-tile ${isVisible ? "is-flipped" : ""} ${card.matched ? "is-matched" : ""}"
                        data-card-index="${index}"
                        type="button"
                        ${card.matched || completed ? "disabled" : ""}
                    >
                        <span class="game-memory-tile__face game-memory-tile__front" aria-hidden="true"><i class="fas fa-question"></i></span>
                        <span class="game-memory-tile__face game-memory-tile__back" aria-hidden="true"><i class="fas ${card.icon}"></i></span>
                    </button>
                `;
            }).join("");
        }

        function finishMatching() {
            completed = true;
            const extraTurns = Math.max(0, turns - symbols.length);
            const score = Math.max(40, 100 - extraTurns * 4);
            status.textContent = `Round complete in ${turns} turns.`;
            showResult("All pairs matched", `${symbols.length} pairs completed in ${turns} turns.`, score, "success");
            renderCards();
            persistResult({
                game_type: "matching",
                challenge: `${symbols.length}-pair visual match`,
                user_response: `${matchedPairs}/${symbols.length} pairs in ${turns} turns`,
                is_successful: "true",
                score: String(score),
            });
        }

        function buildMatchCards() {
            if (resolutionTimer) {
                window.clearTimeout(resolutionTimer);
            }
            cards = shuffle(symbols.flatMap((symbol) => [
                { ...symbol, key: `${symbol.id}-a`, matched: false },
                { ...symbol, key: `${symbol.id}-b`, matched: false },
            ]));
            flipped = [];
            matchedPairs = 0;
            turns = 0;
            boardLocked = false;
            completed = false;
            status.textContent = "Choose two cards to look for a match.";
            clearResult();
            updateMatchProgress();
            renderCards();
        }

        function handleCard(index) {
            const card = cards[index];
            if (!card || boardLocked || completed || card.matched || flipped.includes(index)) {
                return;
            }
            flipped.push(index);
            renderCards();
            if (flipped.length !== 2) {
                status.textContent = "Choose one more card.";
                return;
            }

            turns += 1;
            boardLocked = true;
            const [firstIndex, secondIndex] = flipped;
            const isMatch = cards[firstIndex].id === cards[secondIndex].id;
            if (isMatch) {
                cards[firstIndex].matched = true;
                cards[secondIndex].matched = true;
                matchedPairs += 1;
                flipped = [];
                boardLocked = false;
                updateMatchProgress();
                status.textContent = `Match found. ${symbols.length - matchedPairs} pairs remain.`;
                renderCards();
                if (matchedPairs === symbols.length) {
                    finishMatching();
                }
                return;
            }

            updateMatchProgress();
            status.textContent = "Those cards do not match. They will turn back over.";
            resolutionTimer = window.setTimeout(() => {
                flipped = [];
                boardLocked = false;
                renderCards();
                status.textContent = "Choose two cards to try again.";
            }, 800);
        }

        matchGrid.addEventListener("click", (event) => {
            const button = event.target.closest("[data-card-index]");
            if (button) {
                handleCard(Number(button.dataset.cardIndex));
            }
        });
        resetButton.addEventListener("click", buildMatchCards);
        buildMatchCards();
    }

    const sequenceForm = root.querySelector("[data-sequence-form]");
    if (sequenceForm) {
        const display = root.querySelector("[data-sequence-display]");
        const countdown = root.querySelector("[data-sequence-countdown]");
        const input = root.querySelector("#sequence-answer");
        const submitButton = root.querySelector("[data-sequence-submit]");
        const resetButton = root.querySelector("[data-sequence-reset]");
        const status = root.querySelector("[data-sequence-status]");
        const lengthButtons = Array.from(root.querySelectorAll("[data-sequence-length]"));
        let sequence = "";
        let sequenceLength = 5;
        let sequenceHidden = false;
        let sequenceCompleted = false;
        let countdownTimer = null;

        function stopSequenceTimer() {
            if (countdownTimer) {
                window.clearInterval(countdownTimer);
                countdownTimer = null;
            }
        }

        function buildSequence() {
            stopSequenceTimer();
            clearResult();
            sequence = Array.from({ length: sequenceLength }, () => Math.floor(Math.random() * 10)).join("");
            sequenceHidden = false;
            sequenceCompleted = false;
            display.textContent = sequence.split("").join(" ");
            input.value = "";
            input.maxLength = sequenceLength;
            input.disabled = true;
            submitButton.disabled = true;
            status.textContent = "Study the sequence until it hides.";
            let seconds = 4;
            countdown.textContent = `${seconds} seconds`;
            countdownTimer = window.setInterval(() => {
                seconds -= 1;
                if (seconds > 0) {
                    countdown.textContent = `${seconds} second${seconds === 1 ? "" : "s"}`;
                    return;
                }
                stopSequenceTimer();
                sequenceHidden = true;
                display.textContent = Array(sequenceLength).fill("-").join(" ");
                countdown.textContent = "Enter it now";
                status.textContent = `Enter all ${sequenceLength} digits in the original order.`;
                input.disabled = false;
                submitButton.disabled = false;
                input.focus();
            }, 1000);
        }

        sequenceForm.addEventListener("submit", (event) => {
            event.preventDefault();
            if (!sequenceHidden || sequenceCompleted) {
                return;
            }
            const answer = input.value.replace(/\D/g, "").slice(0, sequenceLength);
            input.value = answer;
            if (answer.length !== sequenceLength) {
                status.textContent = `Enter exactly ${sequenceLength} digits.`;
                return;
            }
            sequenceCompleted = true;
            input.disabled = true;
            submitButton.disabled = true;
            const correctPositions = [...answer].filter((digit, index) => digit === sequence[index]).length;
            const isCorrect = answer === sequence;
            const score = Math.round((correctPositions / sequenceLength) * 100);
            display.textContent = sequence.split("").join(" ");
            status.textContent = isCorrect
                ? "The full sequence is correct."
                : `${correctPositions} of ${sequenceLength} positions were correct.`;
            showResult(
                isCorrect ? "Sequence recalled" : "Round complete",
                isCorrect ? "Every digit was in the correct position." : `The sequence was ${sequence.split("").join(" ")}.`,
                score,
                isCorrect ? "success" : "neutral",
            );
            persistResult({
                game_type: "number_sequence",
                challenge: `${sequenceLength}-digit sequence`,
                user_response: answer,
                is_successful: String(isCorrect),
                score: String(score),
            });
        });

        lengthButtons.forEach((button) => {
            button.addEventListener("click", () => {
                sequenceLength = Number(button.dataset.sequenceLength);
                lengthButtons.forEach((item) => item.classList.toggle("is-active", item === button));
                buildSequence();
            });
        });
        resetButton.addEventListener("click", buildSequence);
        buildSequence();
    }

    const wordForm = root.querySelector("[data-word-form]");
    if (wordForm) {
        const wordSets = [
            ["Apple", "River", "Chair", "Garden", "Blue"],
            ["Coffee", "Window", "Train", "Yellow", "Book"],
            ["Doctor", "Market", "Flower", "Silver", "Bread"],
            ["Morning", "Pencil", "Cloud", "Kitchen", "Green"],
            ["Family", "Bridge", "Orange", "Clock", "Music"],
            ["Bottle", "School", "Mountain", "White", "Phone"],
        ];
        const listNode = root.querySelector("[data-word-list]");
        const countdown = root.querySelector("[data-word-countdown]");
        const input = root.querySelector("#word-answer");
        const submitButton = root.querySelector("[data-word-submit]");
        const resetButton = root.querySelector("[data-word-reset]");
        const status = root.querySelector("[data-word-status]");
        let currentWords = [];
        let wordsHidden = false;
        let wordCompleted = false;
        let countdownTimer = null;

        function stopWordTimer() {
            if (countdownTimer) {
                window.clearInterval(countdownTimer);
                countdownTimer = null;
            }
        }

        function buildWordGame() {
            stopWordTimer();
            clearResult();
            currentWords = shuffle(wordSets)[0];
            wordsHidden = false;
            wordCompleted = false;
            listNode.innerHTML = currentWords.map((word) => `<span>${word}</span>`).join("");
            input.value = "";
            input.disabled = true;
            submitButton.disabled = true;
            status.textContent = "Study each word until the list hides.";
            let seconds = 6;
            countdown.textContent = `${seconds} seconds`;
            countdownTimer = window.setInterval(() => {
                seconds -= 1;
                if (seconds > 0) {
                    countdown.textContent = `${seconds} second${seconds === 1 ? "" : "s"}`;
                    return;
                }
                stopWordTimer();
                wordsHidden = true;
                listNode.innerHTML = '<span class="is-hidden-word">Words hidden</span>';
                countdown.textContent = "Recall them now";
                status.textContent = "Enter the words you remember, separated by commas.";
                input.disabled = false;
                submitButton.disabled = false;
                input.focus();
            }, 1000);
        }

        wordForm.addEventListener("submit", (event) => {
            event.preventDefault();
            if (!wordsHidden || wordCompleted) {
                return;
            }
            const answers = [...new Set(
                input.value
                    .split(/[,\n]+/)
                    .map((word) => word.trim().toLowerCase())
                    .filter(Boolean),
            )];
            if (!answers.length) {
                status.textContent = "Enter at least one word before checking.";
                return;
            }
            wordCompleted = true;
            input.disabled = true;
            submitButton.disabled = true;
            const expected = currentWords.map((word) => word.toLowerCase());
            const matched = expected.filter((word) => answers.includes(word));
            const score = Math.round((matched.length / expected.length) * 100);
            const isCorrect = matched.length === expected.length;
            listNode.innerHTML = currentWords.map((word) => `<span>${word}</span>`).join("");
            status.textContent = `You recalled ${matched.length} of ${expected.length} unique words.`;
            showResult(
                isCorrect ? "All words recalled" : "Round complete",
                isCorrect ? "Every word was recalled once." : `The words were ${currentWords.join(", ")}.`,
                score,
                isCorrect ? "success" : "neutral",
            );
            persistResult({
                game_type: "word_recall",
                challenge: `${expected.length}-word recall`,
                user_response: answers.join(", ").slice(0, 255),
                is_successful: String(isCorrect),
                score: String(score),
            });
        });

        resetButton.addEventListener("click", buildWordGame);
        buildWordGame();
    }
})();
