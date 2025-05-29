/**
 * FakeNews Detector - Main JavaScript
 * Handles UI interactions, theme toggling, and AJAX requests
 */

document.addEventListener("DOMContentLoaded", function () {
  // Initialize theme
  initializeTheme();

  // Setup theme toggle
  setupThemeToggle();

  // Setup smooth scrolling for anchor links
  setupSmoothScrolling();

  // Setup any character counters
  setupCharacterCounters();
});

/**
 * Initialize theme based on saved preference or system preference
 */
function initializeTheme() {
  // Apply theme to ensure consistency
  applyTheme();

  // Update charts if they exist and the theme changes
  if (typeof Chart !== "undefined") {
    updateChartsForTheme();
  }
}

/**
 * Apply theme based on saved preference or system preference
 */
function applyTheme() {
  if (
    localStorage.getItem("theme") === "dark" ||
    (!localStorage.getItem("theme") &&
      window.matchMedia("(prefers-color-scheme: dark)").matches)
  ) {
    document.documentElement.classList.add("dark");
    document.documentElement.classList.remove("light");
  } else {
    document.documentElement.classList.add("light");
    document.documentElement.classList.remove("dark");
  }
}

/**
 * Setup theme toggle button
 */
function setupThemeToggle() {
  const themeToggle = document.getElementById("theme-toggle");
  if (!themeToggle) return;

  themeToggle.addEventListener("click", function () {
    // Toggle theme class on html element
    if (document.documentElement.classList.contains("dark")) {
      document.documentElement.classList.remove("dark");
      document.documentElement.classList.add("light");
      localStorage.setItem("theme", "light");
    } else {
      document.documentElement.classList.remove("light");
      document.documentElement.classList.add("dark");
      localStorage.setItem("theme", "dark");
    }

    // Update charts if they exist
    if (typeof Chart !== "undefined") {
      updateChartsForTheme();
    }
  });
}

/**
 * Update Chart.js charts when theme changes
 */
function updateChartsForTheme() {
  const isDarkMode = document.documentElement.classList.contains("dark");
  const textColor = isDarkMode ? "#f9fafb" : "#111827";
  const gridColor = isDarkMode
    ? "rgba(255, 255, 255, 0.1)"
    : "rgba(0, 0, 0, 0.1)";

  // Update Chart.js defaults
  if (Chart.defaults) {
    Chart.defaults.color = textColor;
    Chart.defaults.borderColor = gridColor;

    // Update all active charts
    Chart.instances.forEach((chart) => {
      chart.update();
    });
  }
}

/**
 * Setup smooth scrolling for anchor links
 */
function setupSmoothScrolling() {
  document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
    anchor.addEventListener("click", function (e) {
      const targetId = this.getAttribute("href");
      if (targetId === "#") return;

      const targetElement = document.querySelector(targetId);
      if (targetElement) {
        e.preventDefault();

        const navbarHeight = document.querySelector(".navbar").offsetHeight;
        const targetPosition =
          targetElement.getBoundingClientRect().top +
          window.pageYOffset -
          navbarHeight;

        window.scrollTo({
          top: targetPosition,
          behavior: "smooth",
        });
      }
    });
  });
}

/**
 * Setup character counters for textareas
 */
function setupCharacterCounters() {
  const textareas = document.querySelectorAll("textarea[data-count-target]");

  textareas.forEach((textarea) => {
    const targetId = textarea.getAttribute("data-count-target");
    const counterElement = document.getElementById(targetId);

    if (counterElement) {
      // Initial count
      counterElement.textContent = textarea.value.length;

      // Update on input
      textarea.addEventListener("input", function () {
        counterElement.textContent = this.value.length;
      });
    }
  });
}

/**
 * Show loading spinner and hide results
 */
function showLoading() {
  const loadingSpinner = document.getElementById("loadingSpinner");
  const results = document.getElementById("results");
  const errorMessage = document.getElementById("errorMessage");

  if (loadingSpinner) loadingSpinner.style.display = "block";
  if (results) results.style.display = "none";
  if (errorMessage) errorMessage.style.display = "none";
}

/**
 * Hide loading spinner and show results
 */
function hideLoading() {
  const loadingSpinner = document.getElementById("loadingSpinner");
  if (loadingSpinner) loadingSpinner.style.display = "none";
}

/**
 * Show error message
 */
function showError(message) {
  const errorMessage = document.getElementById("errorMessage");
  const errorText = document.getElementById("errorText");
  const results = document.getElementById("results");

  if (errorMessage && errorText) {
    errorText.textContent = message;
    errorMessage.style.display = "block";
    if (results) results.style.display = "none";
  }
}

/**
 * Format number with commas
 */
function formatNumber(num) {
  return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
