/**
 * VeritasAI - Main Frontend Controller
 */

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("analyzerForm");
  const newsInput = document.getElementById("newsInput");
  const submitBtn = document.getElementById("submitBtn");
  const btnSpinner = document.getElementById("btnSpinner");
  const resultsSection = document.getElementById("resultsSection");

  const loadRealSampleBtn = document.getElementById("loadRealSampleBtn");
  const loadFakeSampleBtn = document.getElementById("loadFakeSampleBtn");
  const clearBtn = document.getElementById("clearBtn");

  // Sample Articles
  const REAL_SAMPLE =
    "WASHINGTON (Reuters) - Lawmakers voted overwhelmingly on Thursday to approve a comprehensive infrastructure funding package aimed at modernizing roads, public transit, and municipal water systems nationwide. Federal transportation officials praised the legislative breakthrough, stating that the long-term appropriations will support commercial freight logistics and municipal grid resilience over the coming decade.";

  const FAKE_SAMPLE =
    "SHOCKING EXPOSED: Secret Deep State plot uncovered by whistleblowers!!! You will not believe what mainstream media is desperately hiding from the public! Top secret documents allegedly leaked by patriotic insiders prove an underground globalist cabal has been staging false flags to seize total control. Wake up before it is too late! Share this everywhere before big tech censors it completely! ???";

  // 1. Quick-fill Actions
  loadRealSampleBtn.addEventListener("click", () => {
    newsInput.value = REAL_SAMPLE;
    newsInput.focus();
  });

  loadFakeSampleBtn.addEventListener("click", () => {
    newsInput.value = FAKE_SAMPLE;
    newsInput.focus();
  });

  clearBtn.addEventListener("click", () => {
    newsInput.value = "";
    resultsSection.classList.add("hidden");
    newsInput.focus();
  });

  // 2. Form Submission Handler
  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const textToAnalyze = newsInput.value.trim();
    if (!textToAnalyze) return;

    // Set UI to loading state
    submitBtn.disabled = true;
    btnSpinner.classList.remove("hidden");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({ input: textToAnalyze }),
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.error || `Server responded with HTTP ${response.status}`);
      }

      const data = await response.json();
      renderResults(data);
    } catch (err) {
      alert(`Analysis failed: ${err.message}`);
    } finally {
      submitBtn.disabled = false;
      btnSpinner.classList.add("hidden");
    }
  });

  // 3. Render Results Dashboard
  function renderResults(data) {
    const verdictBadge = document.getElementById("verdictBadge");
    const confidenceScore = document.getElementById("confidenceScore");
    const verdictSummary = document.getElementById("verdictSummary");

    const sourceTypeValue = document.getElementById("sourceTypeValue");
    const articleTitleMeta = document.getElementById("articleTitleMeta");
    const articleTitleValue = document.getElementById("articleTitleValue");

    const realPctText = document.getElementById("realPctText");
    const realProgressBar = document.getElementById("realProgressBar");
    const fakePctText = document.getElementById("fakePctText");
    const fakeProgressBar = document.getElementById("fakeProgressBar");

    const credibilityCard = document.getElementById("credibilityCard");
    const credibilityStatusBadge = document.getElementById("credibilityStatusBadge");
    const credibilityContent = document.getElementById("credibilityContent");
    const plainTextNotice = document.getElementById("plainTextNotice");
    const credScoreNumber = document.getElementById("credScoreNumber");
    const credMeterBar = document.getElementById("credMeterBar");
    const credDomain = document.getElementById("credDomain");
    const credHttps = document.getElementById("credHttps");
    const credFlagsList = document.getElementById("credFlagsList");

    const explanationsList = document.getElementById("explanationsList");

    // A. Verdict Badge & Confidence
    const isReal = data.verdict === "REAL";
    verdictBadge.textContent = isReal ? "REAL ✅" : "FAKE ❌";
    verdictBadge.className = `verdict-badge ${isReal ? "verdict-real" : "verdict-fake"}`;
    confidenceScore.textContent = `${data.confidence.toFixed(1)}% Confidence`;

    verdictSummary.textContent = isReal
      ? "Classified as authentic journalistic content based on calibrated lexical probabilities and verified sourcing signals."
      : "Flagged as probable misinformation or clickbait due to sensationalist phrasing, urgent buzzwords, or source risk factors.";

    // B. Metadata
    const isUrl = data.source_type === "url";
    sourceTypeValue.textContent = isUrl ? "Live Web URL" : "Direct Plain Text";

    if (isUrl && data.article_meta && data.article_meta.title) {
      articleTitleMeta.classList.remove("hidden");
      articleTitleValue.textContent = data.article_meta.title;
    } else {
      articleTitleMeta.classList.add("hidden");
    }

    // C. Probability Distribution Bars
    const realPct = data.probabilities.real;
    const fakePct = data.probabilities.fake;

    realPctText.textContent = `${realPct.toFixed(1)}%`;
    realProgressBar.style.width = `${realPct}%`;

    fakePctText.textContent = `${fakePct.toFixed(1)}%`;
    fakeProgressBar.style.width = `${fakePct}%`;

    // D. Website Credibility Card
    if (isUrl && data.credibility) {
      credibilityContent.classList.remove("hidden");
      plainTextNotice.classList.add("hidden");

      const status = data.credibility.status;
      credibilityStatusBadge.textContent = status;
      credibilityStatusBadge.className = `status-badge status-${status.toLowerCase()}`;

      credScoreNumber.textContent = `${data.credibility.score} / 100`;
      credMeterBar.style.width = `${data.credibility.score}%`;

      credDomain.textContent = data.credibility.domain;
      credHttps.textContent = data.credibility.https ? "HTTPS (Encrypted)" : "HTTP (Insecure)";

      credFlagsList.innerHTML = "";
      if (data.credibility.flags && data.credibility.flags.length > 0) {
        data.credibility.flags.forEach((flag) => {
          const li = document.createElement("li");
          li.textContent = flag;
          credFlagsList.appendChild(li);
        });
      } else {
        const li = document.createElement("li");
        li.textContent = "No adverse domain flags detected.";
        credFlagsList.appendChild(li);
      }
    } else {
      credibilityContent.classList.add("hidden");
      plainTextNotice.classList.remove("hidden");
      credibilityStatusBadge.textContent = "Text Mode";
      credibilityStatusBadge.className = "status-badge status-unverified";
    }

    // E. Explanations List
    explanationsList.innerHTML = "";
    if (data.explanations && data.explanations.length > 0) {
      data.explanations.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = item;
        explanationsList.appendChild(li);
      });
    }

    // F. Smooth Reveal
    resultsSection.classList.remove("hidden");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }
});
