/**
 * BigQuery Release Notes & Tweet Broadcaster
 * Plain Vanilla JavaScript Application
 */

(function () {
  'use strict';

  // Application State
  const state = {
    feedData: null,
    selectedItemIds: new Set(),
    activeFilter: 'all',
    searchQuery: '',
    modalItems: [],
    currentStylePreset: 'catchy',
    isDarkTheme: false
  };

  // DOM Elements
  const elements = {
    refreshBtn: document.getElementById('refreshBtn'),
    refreshSpinner: document.getElementById('refreshSpinner'),
    refreshBtnText: document.getElementById('refreshBtnText'),
    lastUpdatedText: document.getElementById('lastUpdatedText'),
    lastUpdatedBadge: document.getElementById('lastUpdatedBadge'),
    themeToggleBtn: document.getElementById('themeToggleBtn'),

    searchInput: document.getElementById('searchInput'),
    clearSearchBtn: document.getElementById('clearSearchBtn'),
    categoryFilters: document.getElementById('categoryFilters'),

    selectionBar: document.getElementById('selectionBar'),
    selectedCountBadge: document.getElementById('selectedCountBadge'),
    btnSelectedCount: document.getElementById('btnSelectedCount'),
    tweetSelectedBtn: document.getElementById('tweetSelectedBtn'),
    clearSelectionBtn: document.getElementById('clearSelectionBtn'),

    loadingState: document.getElementById('loadingState'),
    errorState: document.getElementById('errorState'),
    errorMessage: document.getElementById('errorMessage'),
    retryBtn: document.getElementById('retryBtn'),
    emptyState: document.getElementById('emptyState'),
    resetFilterBtn: document.getElementById('resetFilterBtn'),
    feedEntries: document.getElementById('feedEntries'),

    // Category Counts
    countAll: document.getElementById('countAll'),
    countFeature: document.getElementById('countFeature'),
    countChange: document.getElementById('countChange'),
    countAnnouncement: document.getElementById('countAnnouncement'),
    countDeprecated: document.getElementById('countDeprecated'),
    countIssue: document.getElementById('countIssue'),
    countSecurity: document.getElementById('countSecurity'),

    // Modal Elements
    tweetModalOverlay: document.getElementById('tweetModalOverlay'),
    closeModalBtn: document.getElementById('closeModalBtn'),
    tweetTextarea: document.getElementById('tweetTextarea'),
    charCount: document.getElementById('charCount'),
    charProgressCircle: document.getElementById('charProgressCircle'),
    charCountWrap: document.querySelector('.char-count-wrap'),
    modalCategoryBadge: document.getElementById('modalCategoryBadge'),
    modalDate: document.getElementById('modalDate'),
    modalSummaryText: document.getElementById('modalSummaryText'),
    tweetLinkDomain: document.getElementById('tweetLinkDomain'),
    copyTweetBtn: document.getElementById('copyTweetBtn'),
    publishTweetBtn: document.getElementById('publishTweetBtn'),
    fontSelect: document.getElementById('fontSelect'),
    toastContainer: document.getElementById('toastContainer')
  };

  // Initialize
  function init() {
    setupTheme();
    setupFont();
    bindEvents();
    fetchFeed();
  }

  // Theme Management
  function setupTheme() {
    const savedTheme = localStorage.getItem('bq_theme');
    if (savedTheme === 'dark' || (!savedTheme && window.matchMedia('(prefers-color-scheme: dark)').matches)) {
      document.body.classList.add('dark-theme');
      document.body.classList.remove('light-theme');
      state.isDarkTheme = true;
    } else {
      document.body.classList.add('light-theme');
      document.body.classList.remove('dark-theme');
      state.isDarkTheme = false;
    }
  }

  function toggleTheme() {
    state.isDarkTheme = !state.isDarkTheme;
    if (state.isDarkTheme) {
      document.body.classList.add('dark-theme');
      document.body.classList.remove('light-theme');
      localStorage.setItem('bq_theme', 'dark');
      showToast('Switched to Dark Mode 🌙');
    } else {
      document.body.classList.add('light-theme');
      document.body.classList.remove('dark-theme');
      localStorage.setItem('bq_theme', 'light');
      showToast('Switched to Light Mode ☀️');
    }
  }

  // Font Management
  const FONT_CLASSES = ['font-bevietnam', 'font-jakarta', 'font-outfit', 'font-inter', 'font-mono'];

  function setupFont() {
    const savedFont = localStorage.getItem('bq_font') || 'font-bevietnam';
    applyFontClass(savedFont);
    if (elements.fontSelect) {
      elements.fontSelect.value = savedFont;
    }
  }

  function applyFontClass(fontClass) {
    FONT_CLASSES.forEach(cls => document.body.classList.remove(cls));
    document.body.classList.add(fontClass);
  }

  function changeFont(fontClass) {
    applyFontClass(fontClass);
    localStorage.setItem('bq_font', fontClass);
    const selectedOption = elements.fontSelect.options[elements.fontSelect.selectedIndex];
    showToast(`Đã đổi font: ${selectedOption ? selectedOption.text : fontClass} ✨`);
  }

  // Event Listeners
  function bindEvents() {
    elements.refreshBtn.addEventListener('click', () => fetchFeed(true));
    elements.retryBtn.addEventListener('click', () => fetchFeed(false));
    elements.themeToggleBtn.addEventListener('click', toggleTheme);
    if (elements.fontSelect) {
      elements.fontSelect.addEventListener('change', (e) => changeFont(e.target.value));
    }

    // Search
    elements.searchInput.addEventListener('input', (e) => {
      state.searchQuery = e.target.value.trim().toLowerCase();
      elements.clearSearchBtn.classList.toggle('hidden', state.searchQuery.length === 0);
      renderFeed();
    });

    elements.clearSearchBtn.addEventListener('click', () => {
      elements.searchInput.value = '';
      state.searchQuery = '';
      elements.clearSearchBtn.classList.add('hidden');
      renderFeed();
    });

    // Reset Filters
    elements.resetFilterBtn.addEventListener('click', () => {
      state.activeFilter = 'all';
      state.searchQuery = '';
      elements.searchInput.value = '';
      elements.clearSearchBtn.classList.add('hidden');
      document.querySelectorAll('.filter-pill').forEach(p => {
        p.classList.toggle('active', p.dataset.category === 'all');
      });
      renderFeed();
    });

    // Filter Pills
    elements.categoryFilters.addEventListener('click', (e) => {
      const pill = e.target.closest('.filter-pill');
      if (!pill) return;
      document.querySelectorAll('.filter-pill').forEach(p => p.classList.remove('active'));
      pill.classList.add('active');
      state.activeFilter = pill.dataset.category;
      renderFeed();
    });

    // Selection Bar Actions
    elements.clearSelectionBtn.addEventListener('click', clearAllSelections);
    elements.tweetSelectedBtn.addEventListener('click', () => {
      const selectedItems = getSelectedItems();
      if (selectedItems.length > 0) {
        openTweetModal(selectedItems);
      }
    });

    // Modal Actions
    elements.closeModalBtn.addEventListener('click', closeModal);
    elements.tweetModalOverlay.addEventListener('click', (e) => {
      if (e.target === elements.tweetModalOverlay) closeModal();
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !elements.tweetModalOverlay.classList.contains('hidden')) {
        closeModal();
      }
      if (e.key === '/' && document.activeElement !== elements.searchInput && elements.tweetModalOverlay.classList.contains('hidden')) {
        e.preventDefault();
        elements.searchInput.focus();
      }
    });

    elements.tweetTextarea.addEventListener('input', updateCharCount);

    // Style presets
    document.querySelectorAll('.preset-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state.currentStylePreset = btn.dataset.style;
        updateTweetTextarea();
      });
    });

    // Modal Footer buttons
    elements.copyTweetBtn.addEventListener('click', () => {
      copyToClipboard(elements.tweetTextarea.value, 'Tweet text copied to clipboard! 📋');
    });

    elements.publishTweetBtn.addEventListener('click', publishTweet);
  }

  // Fetch Feed Data from API
  async function fetchFeed(isRefresh = false) {
    if (isRefresh) {
      elements.refreshSpinner.classList.add('is-spinning');
      elements.refreshBtn.disabled = true;
      elements.refreshBtnText.textContent = 'Updating...';
    } else {
      elements.loadingState.classList.remove('hidden');
      elements.feedEntries.classList.add('hidden');
    }

    elements.errorState.classList.add('hidden');

    try {
      const res = await fetch('/api/feed?t=' + Date.now());
      if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
      const data = await res.json();

      if (!data.success) throw new Error(data.error || 'Failed to parse feed');

      state.feedData = data;
      elements.lastUpdatedText.textContent = `Updated ${data.fetched_at || 'Just now'}`;

      updateCategoryCounts(data);
      renderFeed();

      if (isRefresh) {
        showToast('✨ BigQuery release notes refreshed successfully!');
      }
    } catch (err) {
      console.error('Error fetching release notes:', err);
      elements.errorMessage.textContent = err.message || 'Unable to fetch BigQuery feed.';
      elements.errorState.classList.remove('hidden');
      elements.feedEntries.classList.add('hidden');
      showToast('⚠️ Failed to load release notes.', 4000);
    } finally {
      elements.loadingState.classList.add('hidden');
      elements.feedEntries.classList.remove('hidden');
      elements.refreshSpinner.classList.remove('is-spinning');
      elements.refreshBtn.disabled = false;
      elements.refreshBtnText.textContent = 'Refresh';
    }
  }

  // Category counts calculation
  function updateCategoryCounts(data) {
    let total = 0;
    const counts = {
      Feature: 0,
      Change: 0,
      Announcement: 0,
      Deprecated: 0,
      Issue: 0,
      Security: 0
    };

    data.entries.forEach(entry => {
      entry.items.forEach(item => {
        total++;
        if (counts[item.category] !== undefined) {
          counts[item.category]++;
        }
      });
    });

    elements.countAll.textContent = total;
    elements.countFeature.textContent = counts.Feature;
    elements.countChange.textContent = counts.Change;
    elements.countAnnouncement.textContent = counts.Announcement;
    elements.countDeprecated.textContent = counts.Deprecated;
    elements.countIssue.textContent = counts.Issue;
    elements.countSecurity.textContent = counts.Security;
  }

  // Render Feed Items
  function renderFeed() {
    if (!state.feedData || !state.feedData.entries) return;

    elements.feedEntries.innerHTML = '';
    let visibleUpdatesCount = 0;

    state.feedData.entries.forEach(entry => {
      // Filter items in this entry
      const matchingItems = entry.items.filter(item => {
        // Category filter
        if (state.activeFilter !== 'all' && item.category !== state.activeFilter) {
          return false;
        }

        // Search query filter
        if (state.searchQuery) {
          const matchDate = entry.title.toLowerCase().includes(state.searchQuery);
          const matchCategory = item.category.toLowerCase().includes(state.searchQuery);
          const matchText = item.text_summary.toLowerCase().includes(state.searchQuery);
          const matchHtml = item.html_content.toLowerCase().includes(state.searchQuery);
          if (!matchDate && !matchCategory && !matchText && !matchHtml) {
            return false;
          }
        }
        return true;
      });

      if (matchingItems.length === 0) return;

      visibleUpdatesCount += matchingItems.length;

      // Create Date Group Container
      const dateGroup = document.createElement('div');
      dateGroup.className = 'date-group';

      // Group Header
      const header = document.createElement('div');
      header.className = 'date-group-header';
      header.innerHTML = `
        <div class="date-title-wrap">
          <svg class="date-icon" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="3" y="4" width="18" height="18" rx="2" ry="2"></rect>
            <line x1="16" y1="2" x2="16" y2="6"></line>
            <line x1="8" y1="2" x2="8" y2="6"></line>
            <line x1="3" y1="10" x2="21" y2="10"></line>
          </svg>
          <span class="date-title">${escapeHtml(entry.title)}</span>
        </div>
        <a href="${escapeHtml(entry.link)}" target="_blank" rel="noopener noreferrer" class="doc-link">
          Official Docs
          <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path>
            <polyline points="15 3 21 3 21 9"></polyline>
            <line x1="10" y1="14" x2="21" y2="3"></line>
          </svg>
        </a>
      `;
      dateGroup.appendChild(header);

      // Render Each Update Card
      matchingItems.forEach(item => {
        const isSelected = state.selectedItemIds.has(item.item_id);
        const card = document.createElement('article');
        card.className = `update-card ${isSelected ? 'selected' : ''}`;
        card.dataset.itemId = item.item_id;

        const categoryClass = getBadgeClass(item.category);

        card.innerHTML = `
          <div class="update-card-header">
            <div class="update-meta-left">
              <input type="checkbox" class="item-checkbox" data-id="${item.item_id}" ${isSelected ? 'checked' : ''} title="Select this update">
              <span class="badge ${categoryClass}">
                ${item.category_emoji || '📌'} ${escapeHtml(item.category)}
              </span>
            </div>
          </div>
          
          <div class="update-content">
            ${item.html_content}
          </div>

          <div class="update-card-footer">
            <button class="btn-card-action" data-action="copy-text" data-id="${item.item_id}" title="Copy summary text">
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
              Copy
            </button>
            <button class="btn-card-action btn-card-tweet" data-action="tweet" data-id="${item.item_id}" title="Compose and post Tweet">
              <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor">
                <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"/>
              </svg>
              Tweet
            </button>
          </div>
        `;

        // Card events
        const checkbox = card.querySelector('.item-checkbox');
        checkbox.addEventListener('change', (e) => {
          e.stopPropagation();
          toggleItemSelection(item.item_id, checkbox.checked);
        });

        const tweetBtn = card.querySelector('[data-action="tweet"]');
        tweetBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          openTweetModal([item]);
        });

        const copyBtn = card.querySelector('[data-action="copy-text"]');
        copyBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          copyToClipboard(`${item.date} - ${item.category}:\n${item.text_summary}\nLink: ${item.link}`, 'Update copied to clipboard! 📋');
        });

        dateGroup.appendChild(card);
      });

      elements.feedEntries.appendChild(dateGroup);
    });

    // Check empty state
    elements.emptyState.classList.toggle('hidden', visibleUpdatesCount > 0);
    updateSelectionBar();
  }

  // Badges helper
  function getBadgeClass(category) {
    switch (category.toLowerCase()) {
      case 'feature': return 'badge-feature';
      case 'change': return 'badge-change';
      case 'announcement': return 'badge-announcement';
      case 'deprecated': return 'badge-deprecated';
      case 'issue': return 'badge-issue';
      case 'security': return 'badge-security';
      default: return 'badge-general';
    }
  }

  // Selection Management
  function toggleItemSelection(itemId, isSelected) {
    if (isSelected) {
      state.selectedItemIds.add(itemId);
    } else {
      state.selectedItemIds.delete(itemId);
    }
    updateCardSelectionStyles();
    updateSelectionBar();
  }

  function clearAllSelections() {
    state.selectedItemIds.clear();
    updateCardSelectionStyles();
    updateSelectionBar();
  }

  function updateCardSelectionStyles() {
    document.querySelectorAll('.update-card').forEach(card => {
      const id = card.dataset.itemId;
      const isSelected = state.selectedItemIds.has(id);
      card.classList.toggle('selected', isSelected);
      const checkbox = card.querySelector('.item-checkbox');
      if (checkbox) checkbox.checked = isSelected;
    });
  }

  function updateSelectionBar() {
    const count = state.selectedItemIds.size;
    if (count > 0) {
      elements.selectionBar.classList.remove('hidden');
      elements.selectedCountBadge.textContent = count;
      elements.btnSelectedCount.textContent = count;
    } else {
      elements.selectionBar.classList.add('hidden');
    }
  }

  function getSelectedItems() {
    const items = [];
    if (!state.feedData) return items;
    state.feedData.entries.forEach(entry => {
      entry.items.forEach(item => {
        if (state.selectedItemIds.has(item.item_id)) {
          items.push(item);
        }
      });
    });
    return items;
  }

  // Tweet Composer Modal
  function openTweetModal(items) {
    if (!items || items.length === 0) return;
    state.modalItems = items;

    // Set preview details for single or multiple items
    if (items.length === 1) {
      const item = items[0];
      elements.modalCategoryBadge.textContent = `${item.category_emoji || '📌'} ${item.category}`;
      elements.modalDate.textContent = item.date;
      elements.modalSummaryText.textContent = item.text_summary;
      elements.tweetLinkDomain.textContent = new URL(item.link).hostname;
    } else {
      elements.modalCategoryBadge.textContent = `Batch (${items.length} updates)`;
      elements.modalDate.textContent = items[0].date;
      elements.modalSummaryText.textContent = items.map(i => `• [${i.category}] ${i.text_summary}`).join('\n');
      elements.tweetLinkDomain.textContent = 'docs.cloud.google.com';
    }

    updateTweetTextarea();
    elements.tweetModalOverlay.classList.remove('hidden');
    setTimeout(() => elements.tweetTextarea.focus(), 100);
  }

  function updateTweetTextarea() {
    if (!state.modalItems || state.modalItems.length === 0) return;

    const items = state.modalItems;
    let tweet = '';

    if (items.length === 1) {
      const item = items[0];
      const emoji = item.category_emoji || '🚀';
      const cleanSummary = item.text_summary;

      if (state.currentStylePreset === 'catchy') {
        tweet = `${emoji} Google #BigQuery Update (${item.date}):\n\n${cleanSummary}\n\n🔗 ${item.link}\n\n#GoogleCloud #DataEngineering #SQL`;
      } else if (state.currentStylePreset === 'concise') {
        tweet = `${emoji} BigQuery (${item.date}): ${cleanSummary}\n${item.link} #BigQuery #GCP`;
      } else if (state.currentStylePreset === 'tech') {
        tweet = `📊 #BigQuery Release Notes [${item.date}]\n• Type: ${item.category}\n• Summary: ${cleanSummary}\n\nRead doc: ${item.link} #CloudData`;
      }
    } else {
      // Multiple items selected
      const date = items[0].date;
      const bullets = items.slice(0, 3).map(i => `${i.category_emoji || '•'} ${i.text_summary.slice(0, 65)}...`).join('\n');
      const link = items[0].link;

      if (state.currentStylePreset === 'catchy') {
        tweet = `🔥 Latest Google #BigQuery Updates (${date}):\n\n${bullets}\n\nFull release notes ⬇️\n🔗 ${link}\n\n#GoogleCloud #BigQuery`;
      } else if (state.currentStylePreset === 'concise') {
        tweet = `BigQuery Updates (${date}): ${items.length} new announcements including ${items[0].category}. Check out: ${link} #BigQuery`;
      } else {
        tweet = `📊 BigQuery Summary (${date}) - ${items.length} releases:\n${bullets}\nDoc: ${link} #GCP #DataWarehouse`;
      }
    }

    elements.tweetTextarea.value = tweet;
    updateCharCount();
  }

  function updateCharCount() {
    const text = elements.tweetTextarea.value;
    const len = text.length;
    elements.charCount.textContent = len;

    const maxLen = 280;
    const circumference = 2 * Math.PI * 10; // 62.83
    const progress = Math.min(len / maxLen, 1);
    const offset = circumference - (progress * circumference);
    elements.charProgressCircle.style.strokeDashoffset = offset;

    elements.charCountWrap.classList.remove('warning', 'danger');
    if (len > 280) {
      elements.charCountWrap.classList.add('danger');
    } else if (len > 250) {
      elements.charCountWrap.classList.add('warning');
    }
  }

  function closeModal() {
    elements.tweetModalOverlay.classList.add('hidden');
    state.modalItems = [];
  }

  function publishTweet() {
    const tweetText = elements.tweetTextarea.value.trim();
    if (!tweetText) {
      showToast('⚠️ Tweet text cannot be empty!');
      return;
    }

    // Twitter Web Intent URL
    const twitterIntentUrl = `https://twitter.com/intent/tweet?text=${encodeURIComponent(tweetText)}`;
    
    // Open in a new tab / window
    window.open(twitterIntentUrl, '_blank', 'noopener,noreferrer,width=600,height=450');
    showToast('🚀 Opening Twitter composer!');
  }

  // Utility: Copy to Clipboard
  async function copyToClipboard(text, successMsg = 'Copied to clipboard! 📋') {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        // Fallback for older browsers
        const textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);
      }
      showToast(successMsg);
    } catch (err) {
      console.error('Failed to copy:', err);
      showToast('⚠️ Could not copy text to clipboard.');
    }
  }

  // Toast Notification
  function showToast(message, duration = 3000) {
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.textContent = message;

    elements.toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(12px) scale(0.95)';
      setTimeout(() => {
        if (toast.parentNode) {
          toast.parentNode.removeChild(toast);
        }
      }, 250);
    }, duration);
  }

  // Helper: Escape HTML string
  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // Start the application
  document.addEventListener('DOMContentLoaded', init);
})();
