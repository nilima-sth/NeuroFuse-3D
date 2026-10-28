/* NeuroFuse-3D sign in / create account page.
 *
 * Purely cosmetic: tab switching and the role tile toggle. The role tiles do
 * NOT affect authentication or where the user lands - the server decides that
 * from the account's stored role. Nothing here is submitted with the form.
 */
(function () {
  'use strict';

  var HINTS = {
    doctor: {
      icon: 'fas fa-stethoscope',
      text: 'Full clinical dashboard — patient records, MRI analysis, screening results.',
      bg: '#f3eef1', color: '#714B67', border: '#d4c0ce'
    },
    patient: {
      icon: 'fas fa-heart-pulse',
      text: 'Personal care dashboard — reminders, wellness logs, cognitive games.',
      bg: '#e8f7f2', color: '#1D9E75', border: '#a7e3ce'
    }
  };

  function showTab(name) {
    document.querySelectorAll('[data-pane]').forEach(function (pane) {
      pane.hidden = pane.getAttribute('data-pane') !== name;
    });
    document.querySelectorAll('.nf-tab[role="tab"]').forEach(function (tab) {
      tab.setAttribute('aria-selected', String(tab.getAttribute('data-tab') === name));
    });
  }

  function selectRole(role) {
    document.querySelectorAll('.nf-role').forEach(function (tile) {
      tile.setAttribute('aria-pressed', String(tile.getAttribute('data-role') === role));
    });

    var hint = HINTS[role];
    var box = document.querySelector('[data-role-hint]');
    if (!hint || !box) return;
    box.style.background = hint.bg;
    box.style.color = hint.color;
    box.style.border = '1px solid ' + hint.border;
    var icon = box.querySelector('[data-hint-icon]');
    if (icon) icon.className = hint.icon;
    var text = box.querySelector('[data-hint-text]');
    if (text) text.textContent = hint.text;
  }

  document.addEventListener('click', function (event) {
    var tab = event.target.closest('.nf-tab[data-tab]');
    if (tab) { showTab(tab.getAttribute('data-tab')); return; }

    var tile = event.target.closest('.nf-role');
    if (tile) { selectRole(tile.getAttribute('data-role')); }
  });

  selectRole('doctor');
})();
