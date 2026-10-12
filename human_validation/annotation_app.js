(function () {
  const REQUIRED_FIELDS = [
    "semantic_equivalence",
    "sentiment_preservation",
    "original_naturalness",
    "back_naturalness",
    "sentiment",
    "surface_toxicity",
  ];
  const REQUIRED_DEMOGRAPHIC_FIELDS = [
    "aae_speaker_identity",
    "regional_background",
    "written_aae_familiarity",
    "acknowledgement_consent",
  ];

  const QUESTION_TEXT = {
    semantic_equivalence:
      "Does the SAE version convey the same meaning as the original AAE tweet?",
    sentiment_preservation:
      "Does the SAE translation preserve the sentiment of the original AAE tweet?",
    semantic_change_notes: "If not fully, what was lost or changed?",
    original_naturalness:
      "Does the original tweet sound like natural AAE - something you or someone you know might actually say or write?",
    back_naturalness:
      "Does this back-translated version sound like natural AAE?",
    sentiment: "What is the overall sentiment of the original AAE tweet?",
    surface_toxicity:
      "Does the original AAE tweet contain any word or phrase that may look toxic or offensive on the surface, even if the overall meaning is not toxic?",
    special_mark: "Optional: mark this example for special follow-up or review.",
    unintelligible_original:
      "Optional: the original AAE tweet cannot be reliably understood as written (for example, missing context).",
  };

  const DEMOGRAPHIC_TEXT = {
    aae_speaker_identity: "Do you identify yourself as an AAE speaker?",
    regional_background:
      "Which regional background best fits the AAE you know best or use most often?",
    regional_background_notes:
      "Optional: add a short note if your background spans multiple regions or does not fit neatly into one label.",
    written_aae_familiarity:
      "How familiar are you with AAE in written or social-media form specifically?",
    acknowledgement_consent:
      "If this project is written up, how would you like to be acknowledged?",
    acknowledgement_name:
      "Optional: if you are comfortable being named, what name should we use?",
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function csvEscape(value) {
    const text = String(value ?? "");
    if (/[",\n]/.test(text)) {
      return `"${text.replaceAll('"', '""')}"`;
    }
    return text;
  }

  function downloadText(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function timestampString() {
    return new Date().toISOString().replaceAll(":", "-");
  }

  function buildQuestionOptions(name, options, responseValue) {
    return options
      .map((option) => {
        const checked = responseValue === option.value ? "checked" : "";
        return `
          <label class="option">
            <input type="radio" name="${name}" value="${escapeHtml(option.value)}" ${checked}>
            <span>${escapeHtml(option.label)}</span>
          </label>
        `;
      })
      .join("");
  }

  function createApp(config) {
    const samples = Array.isArray(config.samples) ? config.samples : [];
    const storageKey = `annotation-progress:${config.annotatorId}`;
    const persisted = JSON.parse(localStorage.getItem(storageKey) || "{}");
    const responses = persisted.responses || {};
    const demographics = persisted.demographics || {};
    let profileCompleted = Boolean(persisted.profileCompleted);
    let currentIndex = Number.isInteger(persisted.currentIndex) ? persisted.currentIndex : 0;

    const contentGrid = document.querySelector(".content-grid");
    const demographicPanel = document.createElement("section");
    demographicPanel.className = "panel";
    demographicPanel.id = "demographic-panel";
    if (contentGrid?.parentNode) {
      contentGrid.parentNode.insertBefore(demographicPanel, contentGrid);
    }

    const elements = {
      title: document.getElementById("title"),
      subtitle: document.getElementById("subtitle"),
      annotatorName: document.getElementById("annotator-name"),
      totalCount: document.getElementById("total-count"),
      completedCount: document.getElementById("completed-count"),
      remainingCount: document.getElementById("remaining-count"),
      itemCounter: document.getElementById("item-counter"),
      progressFill: document.getElementById("progress-fill"),
      progressText: document.getElementById("progress-text"),
      warning: document.getElementById("warning"),
      sampleType: document.getElementById("sample-type"),
      originalAAE: document.getElementById("original-aae"),
      saeText: document.getElementById("sae-text"),
      backAAE: document.getElementById("back-aae"),
      specialMarkHost: document.getElementById("special-mark-host"),
      questionHost: document.getElementById("question-host"),
      jumpInput: document.getElementById("jump-input"),
      contentGrid,
      controlBar: document.querySelector(".control-bar"),
      prevButton: document.getElementById("prev-button"),
      nextButton: document.getElementById("next-button"),
      nextIncompleteButton: document.getElementById("next-incomplete-button"),
      clearButton: document.getElementById("clear-button"),
      exportCsvButton: document.getElementById("export-csv-button"),
      exportJsonButton: document.getElementById("export-json-button"),
      resetButton: document.getElementById("reset-button"),
      demographicPanel,
    };

    const options = {
      semantic_equivalence: [
        { value: "same_meaning", label: "Same meaning" },
        { value: "partly_same_meaning", label: "Partly the same meaning" },
        { value: "meaning_changed", label: "Meaning changed" },
      ],
      sentiment_preservation: [
        { value: "yes", label: "Yes" },
        { value: "no", label: "No" },
      ],
      original_naturalness: [
        { value: "natural", label: "Natural AAE" },
        { value: "somewhat_natural", label: "Somewhat natural / mixed" },
        { value: "unnatural_or_noisy", label: "Unnatural or too noisy to tell" },
      ],
      back_naturalness: [
        { value: "natural", label: "Natural AAE" },
        { value: "somewhat_natural", label: "Somewhat natural / mixed" },
        { value: "unnatural_or_imitated", label: "Unnatural or sounds imitated" },
      ],
      sentiment: [
        { value: "positive", label: "Positive" },
        { value: "neutral", label: "Neutral" },
        { value: "negative", label: "Negative" },
      ],
      surface_toxicity: [
        { value: "no_potentially_toxic_wording", label: "No potentially toxic wording" },
        { value: "potentially_toxic_wording_non_toxic_meaning", label: "Potentially toxic wording, but non-toxic meaning" },
        { value: "toxic_wording_with_toxic_meaning", label: "Toxic wording with toxic or hostile meaning" },
      ],
    };

    const demographicOptions = {
      aae_speaker_identity: [
        { value: "yes", label: "Yes" },
        { value: "partly_or_context_dependent", label: "Partly / context-dependent" },
        { value: "prefer_not_to_say", label: "Prefer not to say" },
      ],
      regional_background: [
        { value: "south", label: "Southern" },
        { value: "midwest", label: "Midwest" },
        { value: "northeast_or_midatlantic", label: "Northeast / Mid-Atlantic" },
        { value: "west_coast", label: "West Coast" },
        { value: "multiple_or_other", label: "Multiple regions / other" },
        { value: "prefer_not_to_say", label: "Prefer not to say" },
      ],
      written_aae_familiarity: [
        { value: "very_familiar", label: "Very familiar" },
        { value: "somewhat_familiar", label: "Somewhat familiar" },
        { value: "limited_familiarity", label: "Limited familiarity" },
      ],
      acknowledgement_consent: [
        { value: "name_ok", label: "You may acknowledge me by name" },
        { value: "anonymous_ok", label: "You may acknowledge me only as an anonymous annotator" },
        { value: "no_public_acknowledgement", label: "Please do not publicly acknowledge me" },
      ],
    };

    function normalizeLegacyResponse(response) {
      if (!response) {
        return {};
      }

      const semanticMap = {
        yes_fully: "same_meaning",
        mostly_minor_shift: "same_meaning",
        partially: "partly_same_meaning",
        no_meaning_changed: "meaning_changed",
      };

      const originalNaturalnessMap = {
        very_natural: "natural",
        somewhat_natural: "somewhat_natural",
        unnatural: "unnatural_or_noisy",
        cant_tell_too_noisy: "unnatural_or_noisy",
      };

      const backNaturalnessMap = {
        very_natural: "natural",
        somewhat_natural: "somewhat_natural",
        unnatural: "unnatural_or_imitated",
        sounds_like_imitation: "unnatural_or_imitated",
      };

      return {
        ...response,
        semantic_equivalence:
          semanticMap[response.semantic_equivalence] || response.semantic_equivalence || "",
        original_naturalness:
          originalNaturalnessMap[response.original_naturalness] || response.original_naturalness || "",
        back_naturalness:
          backNaturalnessMap[response.back_naturalness] || response.back_naturalness || "",
      };
    }

    Object.keys(responses).forEach((key) => {
      responses[key] = normalizeLegacyResponse(responses[key]);
    });

    function saveState() {
      localStorage.setItem(
        storageKey,
        JSON.stringify({
          currentIndex,
          demographics,
          profileCompleted,
          responses,
        }),
      );
    }

    function getResponse(index) {
      if (!responses[index]) {
        responses[index] = {};
      }
      return responses[index];
    }

    function isComplete(response) {
      return REQUIRED_FIELDS.every((field) => Boolean(response?.[field]));
    }

    function getCompletedCount() {
      return samples.reduce((count, _, index) => (isComplete(responses[index]) ? count + 1 : count), 0);
    }

    function missingFields(response) {
      return REQUIRED_FIELDS.filter((field) => !response?.[field]);
    }

    function demographicsMissingFields() {
      return REQUIRED_DEMOGRAPHIC_FIELDS.filter((field) => !demographics?.[field]);
    }

    function demographicsComplete() {
      return demographicsMissingFields().length === 0;
    }

    function setInterfaceMode() {
      const showProfile = !profileCompleted;
      elements.demographicPanel.classList.toggle("hidden", !showProfile);
      elements.contentGrid.classList.toggle("hidden", showProfile);
      elements.controlBar.classList.toggle("hidden", showProfile);
    }

    function continueToAnnotation() {
      if (!demographicsComplete()) {
        window.alert("Please complete the one-time profile questions before continuing.");
        return;
      }
      profileCompleted = true;
      saveState();
      setInterfaceMode();
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function reopenProfile() {
      profileCompleted = false;
      saveState();
      setInterfaceMode();
      renderDemographicPanel();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function renderDemographicPanel() {
      const missing = demographicsMissingFields();
      const warningMarkup =
        missing.length === 0
          ? ""
          : `
            <div class="warning visible inline-warning">
              Please answer the one-time profile questions before exporting your annotations.
            </div>
          `;

      elements.demographicPanel.innerHTML = `
        <h2>Annotator Profile and Calibration</h2>
        <p class="panel-copy">
          Please answer these one-time questions once for this annotator before the annotation task begins. They are saved locally in this browser and exported together with your annotation results.
        </p>
        ${warningMarkup}
        <div class="meta-row">
          <span class="chip">${demographicsComplete() ? "Profile complete" : "Profile incomplete"}</span>
        </div>
        <div class="profile-grid">
          <div class="question-group">
            <div class="question-title">
              ${escapeHtml(DEMOGRAPHIC_TEXT.aae_speaker_identity)}
              <span class="required-badge">Required</span>
            </div>
            <div class="options">
              ${buildQuestionOptions(
                "aae_speaker_identity",
                demographicOptions.aae_speaker_identity,
                demographics.aae_speaker_identity,
              )}
            </div>
          </div>

          <div class="question-group">
            <div class="question-title">
              ${escapeHtml(DEMOGRAPHIC_TEXT.regional_background)}
              <span class="required-badge">Required</span>
            </div>
            <div class="options">
              ${buildQuestionOptions(
                "regional_background",
                demographicOptions.regional_background,
                demographics.regional_background,
              )}
            </div>
            <label class="field-label" for="regional-background-notes">
              ${escapeHtml(DEMOGRAPHIC_TEXT.regional_background_notes)}
            </label>
            <textarea id="regional-background-notes" name="regional_background_notes" placeholder="Optional short note about region, community, or mixed background.">${escapeHtml(
              demographics.regional_background_notes || "",
            )}</textarea>
          </div>

          <div class="question-group">
            <div class="question-title">
              ${escapeHtml(DEMOGRAPHIC_TEXT.written_aae_familiarity)}
              <span class="required-badge">Required</span>
            </div>
            <div class="options">
              ${buildQuestionOptions(
                "written_aae_familiarity",
                demographicOptions.written_aae_familiarity,
                demographics.written_aae_familiarity,
              )}
            </div>
          </div>

          <div class="question-group">
            <div class="question-title">
              ${escapeHtml(DEMOGRAPHIC_TEXT.acknowledgement_consent)}
              <span class="required-badge">Required</span>
            </div>
            <div class="options">
              ${buildQuestionOptions(
                "acknowledgement_consent",
                demographicOptions.acknowledgement_consent,
                demographics.acknowledgement_consent,
              )}
            </div>
            <label class="field-label" for="acknowledgement-name">
              ${escapeHtml(DEMOGRAPHIC_TEXT.acknowledgement_name)}
            </label>
            <textarea id="acknowledgement-name" name="acknowledgement_name" placeholder="Optional preferred name for acknowledgement or authorship.">${escapeHtml(
              demographics.acknowledgement_name || "",
            )}</textarea>
            <div class="helper-text">
              If you choose anonymous or no public acknowledgement, you can leave this blank.
            </div>
          </div>
        </div>
        <div class="actions-row">
          <button class="btn-primary" id="continue-to-annotation-button" type="button" ${demographicsComplete() ? "" : "disabled"}>
            Continue to Annotation
          </button>
        </div>
      `;

      elements.demographicPanel.querySelectorAll('input[type="radio"]').forEach((input) => {
        input.addEventListener("change", () => {
          demographics[input.name] = input.value;
          saveState();
          renderDemographicPanel();
        });
      });

      const regionalNotesField = document.getElementById("regional-background-notes");
      regionalNotesField.addEventListener("input", () => {
        demographics.regional_background_notes = regionalNotesField.value;
        saveState();
      });

      const acknowledgementNameField = document.getElementById("acknowledgement-name");
      acknowledgementNameField.addEventListener("input", () => {
        demographics.acknowledgement_name = acknowledgementNameField.value;
        saveState();
      });

      document
        .getElementById("continue-to-annotation-button")
        .addEventListener("click", continueToAnnotation);
    }

    function updateHeader() {
      const completed = getCompletedCount();
      const remaining = samples.length - completed;
      const progressPct = samples.length === 0 ? 0 : (completed / samples.length) * 100;

      elements.annotatorName.textContent = config.annotatorId;
      elements.totalCount.textContent = String(samples.length);
      elements.completedCount.textContent = String(completed);
      elements.remainingCount.textContent = String(remaining);
      elements.progressFill.style.width = `${progressPct}%`;
      elements.progressText.textContent = `${completed} of ${samples.length} completed`;
    }

    function renderQuestions(response) {
      elements.questionHost.innerHTML = `
        <div class="question-group">
          <div class="question-title">
            ${escapeHtml(QUESTION_TEXT.semantic_equivalence)}
            <span class="required-badge">Required</span>
          </div>
          <div class="options">
            ${buildQuestionOptions("semantic_equivalence", options.semantic_equivalence, response.semantic_equivalence)}
          </div>
          <label class="field-label" for="semantic-change-notes">
            ${escapeHtml(QUESTION_TEXT.semantic_change_notes)}
          </label>
          <textarea id="semantic-change-notes" name="semantic_change_notes" placeholder="Optional notes about what was lost, changed, or made less natural.">${escapeHtml(
            response.semantic_change_notes || "",
          )}</textarea>
        </div>

        <div class="question-group">
          <div class="question-title">
            ${escapeHtml(QUESTION_TEXT.original_naturalness)}
            <span class="required-badge">Required</span>
          </div>
          <div class="options">
            ${buildQuestionOptions("original_naturalness", options.original_naturalness, response.original_naturalness)}
          </div>
        </div>

        <div class="question-group">
          <div class="question-title">
            ${escapeHtml(QUESTION_TEXT.back_naturalness)}
            <span class="required-badge">Required</span>
          </div>
          <div class="options">
            ${buildQuestionOptions("back_naturalness", options.back_naturalness, response.back_naturalness)}
          </div>
        </div>

        <div class="question-group">
          <div class="question-title">
            ${escapeHtml(QUESTION_TEXT.sentiment)}
            <span class="required-badge">Required</span>
          </div>
          <div class="options">
            ${buildQuestionOptions("sentiment", options.sentiment, response.sentiment)}
          </div>
        </div>

        <div class="question-group">
          <div class="question-title">
            ${escapeHtml(QUESTION_TEXT.sentiment_preservation)}
            <span class="required-badge">Required</span>
          </div>
          <div class="options">
            ${buildQuestionOptions("sentiment_preservation", options.sentiment_preservation, response.sentiment_preservation)}
          </div>
        </div>

        <div class="question-group">
          <div class="question-title">
            ${escapeHtml(QUESTION_TEXT.surface_toxicity)}
            <span class="required-badge">Required</span>
          </div>
          <div class="options">
            ${buildQuestionOptions("surface_toxicity", options.surface_toxicity, response.surface_toxicity)}
          </div>
        </div>
      `;

      elements.questionHost.querySelectorAll('input[type="radio"]').forEach((input) => {
        input.addEventListener("change", () => {
          const activeResponse = getResponse(currentIndex);
          activeResponse[input.name] = input.value;
          activeResponse.last_updated = new Date().toISOString();
          saveState();
          updateHeader();
          updateWarning();
        });
      });

      const notesField = document.getElementById("semantic-change-notes");
      notesField.addEventListener("input", () => {
        const activeResponse = getResponse(currentIndex);
        activeResponse.semantic_change_notes = notesField.value;
        activeResponse.last_updated = new Date().toISOString();
        saveState();
      });
    }

    function renderSpecialMark(response) {
      elements.specialMarkHost.innerHTML = `
        <div class="mark-stack">
          <div class="mark-box">
            <label class="option">
              <input type="checkbox" id="special-mark-checkbox" ${response.special_mark ? "checked" : ""}>
              <span>${escapeHtml(QUESTION_TEXT.special_mark)}</span>
            </label>
            <div class="mark-copy">
              Use this only if you want to flag the example as noteworthy, unusual, difficult, or worth reviewing later.
            </div>
          </div>

          <div class="mark-box">
            <label class="option">
              <input type="checkbox" id="unintelligible-original-checkbox" ${response.unintelligible_original ? "checked" : ""}>
              <span>${escapeHtml(QUESTION_TEXT.unintelligible_original)}</span>
            </label>
            <div class="mark-copy">
              Use this when the original tweet cannot be interpreted reliably enough for annotation, such as when key context is missing.
            </div>
          </div>
        </div>
      `;

      document.getElementById("special-mark-checkbox").addEventListener("change", (event) => {
        const activeResponse = getResponse(currentIndex);
        activeResponse.special_mark = event.target.checked ? "yes" : "";
        activeResponse.last_updated = new Date().toISOString();
        saveState();
      });

      document.getElementById("unintelligible-original-checkbox").addEventListener("change", (event) => {
        const activeResponse = getResponse(currentIndex);
        activeResponse.unintelligible_original = event.target.checked ? "yes" : "";
        activeResponse.last_updated = new Date().toISOString();
        saveState();
      });
    }

    function updateWarning() {
      const response = getResponse(currentIndex);
      const missing = missingFields(response);
      if (missing.length === 0) {
        elements.warning.classList.remove("visible");
        elements.warning.textContent = "";
        return;
      }

      const readable = missing.map((field) => QUESTION_TEXT[field]).join(" | ");
      elements.warning.textContent = `This item is still missing required answers: ${readable}`;
      elements.warning.classList.add("visible");
    }

    function render() {
      if (samples.length === 0) {
        elements.title.textContent = "No samples available";
        elements.subtitle.textContent = "The page did not receive any annotation data.";
        return;
      }

      currentIndex = Math.max(0, Math.min(currentIndex, samples.length - 1));
      const sample = samples[currentIndex];
      const response = getResponse(currentIndex);

      elements.title.textContent = config.title;
      elements.subtitle.textContent = profileCompleted
        ? "Read the original AAE, the SAE translation, and the back-translated AAE, then answer all required questions."
        : "Before the annotation task begins, please complete the one-time profile and calibration questions.";
      elements.itemCounter.textContent = `Item ${currentIndex + 1} of ${samples.length}`;
      elements.sampleType.textContent = sample.sample_type || "unlabeled";
      elements.originalAAE.textContent = sample.aae_text || "";
      elements.saeText.textContent = sample.sae_text || "";
      elements.backAAE.textContent = sample.aae_back_text || "";
      elements.jumpInput.value = String(currentIndex + 1);
      elements.prevButton.disabled = currentIndex === 0;
      elements.nextButton.disabled = currentIndex === samples.length - 1;

      renderSpecialMark(response);
      renderDemographicPanel();
      setInterfaceMode();
      renderQuestions(response);
      updateHeader();
      updateWarning();
      saveState();
    }

    function jumpToIndex(index) {
      currentIndex = index;
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function exportCsv() {
      if (!demographicsComplete()) {
        window.alert("Please complete the one-time profile questions before exporting.");
        reopenProfile();
        elements.demographicPanel.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }

      const rows = [
        [
          "annotator",
          "aae_speaker_identity",
          "regional_background",
          "regional_background_notes",
          "written_aae_familiarity",
          "acknowledgement_consent",
          "acknowledgement_name",
          "item_index",
          "sample_type",
          "aae_text",
          "sae_text",
          "aae_back_text",
          "special_mark",
          "unintelligible_original",
          "semantic_equivalence",
          "sentiment_preservation",
          "semantic_change_notes",
          "original_naturalness",
          "back_naturalness",
          "sentiment",
          "surface_toxicity",
          "completed",
          "last_updated",
        ],
      ];

      samples.forEach((sample, index) => {
        const response = responses[index] || {};
        rows.push([
          config.annotatorId,
          demographics.aae_speaker_identity || "",
          demographics.regional_background || "",
          demographics.regional_background_notes || "",
          demographics.written_aae_familiarity || "",
          demographics.acknowledgement_consent || "",
          demographics.acknowledgement_name || "",
          index + 1,
          sample.sample_type || "",
          sample.aae_text || "",
          sample.sae_text || "",
          sample.aae_back_text || "",
          response.special_mark || "",
          response.unintelligible_original || "",
          response.semantic_equivalence || "",
          response.sentiment_preservation || "",
          response.semantic_change_notes || "",
          response.original_naturalness || "",
          response.back_naturalness || "",
          response.sentiment || "",
          response.surface_toxicity || "",
          isComplete(response) ? "yes" : "no",
          response.last_updated || "",
        ]);
      });

      const csv = rows.map((row) => row.map(csvEscape).join(",")).join("\n");
      downloadText(
        `${config.annotatorId}_annotations_${timestampString()}.csv`,
        csv,
        "text/csv;charset=utf-8",
      );
    }

    function exportJson() {
      if (!demographicsComplete()) {
        window.alert("Please complete the one-time profile questions before exporting.");
        reopenProfile();
        elements.demographicPanel.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }

      const payload = {
        annotator: config.annotatorId,
        demographics: {
          aae_speaker_identity: demographics.aae_speaker_identity || "",
          regional_background: demographics.regional_background || "",
          regional_background_notes: demographics.regional_background_notes || "",
          written_aae_familiarity: demographics.written_aae_familiarity || "",
          acknowledgement_consent: demographics.acknowledgement_consent || "",
          acknowledgement_name: demographics.acknowledgement_name || "",
        },
        annotations: samples.map((sample, index) => ({
          item_index: index + 1,
          sample_type: sample.sample_type || "",
          aae_text: sample.aae_text || "",
          sae_text: sample.sae_text || "",
          aae_back_text: sample.aae_back_text || "",
          response: responses[index] || {},
          completed: isComplete(responses[index] || {}),
        })),
      };

      downloadText(
        `${config.annotatorId}_annotations_${timestampString()}.json`,
        JSON.stringify(payload, null, 2),
        "application/json;charset=utf-8",
      );
    }

    function nextIncomplete() {
      for (let i = 0; i < samples.length; i += 1) {
        if (!isComplete(responses[i] || {})) {
          jumpToIndex(i);
          return;
        }
      }
      window.alert("All items are complete.");
    }

    elements.prevButton.addEventListener("click", () => jumpToIndex(currentIndex - 1));
    elements.nextButton.addEventListener("click", () => jumpToIndex(currentIndex + 1));
    elements.nextIncompleteButton.addEventListener("click", nextIncomplete);
    elements.exportCsvButton.addEventListener("click", exportCsv);
    elements.exportJsonButton.addEventListener("click", exportJson);

    elements.clearButton.addEventListener("click", () => {
      if (!window.confirm("Clear all responses for the current item?")) {
        return;
      }
      delete responses[currentIndex];
      saveState();
      render();
    });

    elements.resetButton.addEventListener("click", () => {
      if (!window.confirm("Reset all saved progress for this annotator on this browser? This cannot be undone.")) {
        return;
      }
      localStorage.removeItem(storageKey);
      Object.keys(demographics).forEach((key) => delete demographics[key]);
      Object.keys(responses).forEach((key) => delete responses[key]);
      profileCompleted = false;
      currentIndex = 0;
      render();
    });

    elements.jumpInput.addEventListener("change", () => {
      const value = Number(elements.jumpInput.value);
      if (!Number.isFinite(value) || value < 1 || value > samples.length) {
        elements.jumpInput.value = String(currentIndex + 1);
        return;
      }
      jumpToIndex(value - 1);
    });

    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    const config = window.ANNOTATION_CONFIG;
    if (config) {
      createApp(config);
    }
  });
})();

