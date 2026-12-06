/* Glossopoeia Interactive Frontend — Zero-Dependency Archival Philology Workbench */

const state = {
  langId: null,
  summary: null,
  presets: {},
  dictPage: 1,
  dictTotal: 0,
  dictPageSize: 60,
  dictTimer: null,
  // Phylogenetic Language Family Tree state
  family: null,
  selectedNodeId: "n0",
  soundLaws: [],
  cogTimer: null,
};

const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.remove("show"), 2600);
}

// ---------------------------------------------------------------------------
// Playable IPA Audio Engine (Client Cache + Single Active Player + Delegated Click)
// ---------------------------------------------------------------------------
const ipaAudio = {
  currentAudio: null,
  currentBtn: null,
  blobCache: new Map(),
};

function stopCurrentIPA() {
  if (ipaAudio.currentAudio) {
    try { ipaAudio.currentAudio.pause(); } catch (_) {}
    ipaAudio.currentAudio = null;
  }
  if (ipaAudio.currentBtn) {
    ipaAudio.currentBtn.classList.remove("speaking");
    ipaAudio.currentBtn = null;
  }
}

async function playIPA(ipa, btnEl = null) {
  const cleaned = String(ipa || "").trim();
  if (!cleaned) return;
  // Clicking the currently speaking button toggles stop
  if (btnEl && ipaAudio.currentBtn === btnEl && ipaAudio.currentAudio && !ipaAudio.currentAudio.paused) {
    stopCurrentIPA();
    return;
  }
  stopCurrentIPA();

  const voice = $("audioVoice")?.value || "neural_elvish_f";
  const rate = Number($("audioRate")?.value || 145);
  const cacheKey = `${voice}|${rate}|${cleaned}`;

  if (btnEl) {
    btnEl.classList.add("speaking");
    ipaAudio.currentBtn = btnEl;
  }

  try {
    let url = ipaAudio.blobCache.get(cacheKey);
    if (!url) {
      const res = await fetch("/api/ipa/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ipa: cleaned, voice, rate, pitch: 50 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      url = URL.createObjectURL(blob);
      if (ipaAudio.blobCache.size > 180) {
        const firstK = ipaAudio.blobCache.keys().next().value;
        URL.revokeObjectURL(ipaAudio.blobCache.get(firstK));
        ipaAudio.blobCache.delete(firstK);
      }
      ipaAudio.blobCache.set(cacheKey, url);
    }
    const audio = new Audio(url);
    ipaAudio.currentAudio = audio;
    audio.addEventListener("ended", () => {
      if (ipaAudio.currentAudio === audio) stopCurrentIPA();
    });
    audio.addEventListener("error", () => {
      if (ipaAudio.currentAudio === audio) stopCurrentIPA();
    });
    await audio.play();
  } catch (err) {
    stopCurrentIPA();
    toast("Audio playback error: " + err.message);
  }
}

function ipaBtn(ipa, small = true, label = "") {
  if (!ipa) return "";
  const cls = small ? "ipa-play-btn ipa-play-sm" : "ipa-play-btn";
  return `<button type="button" class="${cls}" data-speak-ipa="${esc(ipa)}" title="Play surface IPA: ${esc(ipa)}">🔊${label ? ` ${esc(label)}` : ""}</button>`;
}

function speakTarget(phonemic, phonetic) {
  return (phonetic && String(phonetic).trim()) ? phonetic : (phonemic || "");
}

function ipaDiffers(phonemic, phonetic) {
  if (!phonemic || !phonetic) return false;
  const a = String(phonemic).trim().replace(/^[/[]|[/\]]$/g, "");
  const b = String(phonetic).trim().replace(/^[/[]|[/\]]$/g, "");
  return Boolean(b && a !== b);
}

function formatIpaPair(phonemic, phonetic) {
  if (!phonemic && !phonetic) return "";
  if (ipaDiffers(phonemic, phonetic)) {
    return `<span class="ipa" title="Underlying phonemic">${esc(phonemic)}</span><span class="ipa-arrow">→</span><span class="ipa-surface" title="Surface phonetic (allophonic)">${esc(phonetic)}</span>`;
  }
  return `<span class="ipa">${esc(phonemic || phonetic)}</span>`;
}

document.addEventListener("click", (ev) => {
  const trigger = ev.target.closest("[data-speak-ipa]");
  if (!trigger) return;
  ev.stopPropagation();
  playIPA(trigger.dataset.speakIpa, trigger);
});

function parseBoolOrAuto(val) {
  if (val === "true") return true;
  if (val === "false") return false;
  return "auto";
}

function parseIntOrAuto(val) {
  if (val === "auto" || val === "") return "auto";
  const n = Number(val);
  return Number.isFinite(n) ? n : "auto";
}

function parseFloatOrAuto(val) {
  if (val === "auto" || val === "") return "auto";
  const n = Number(val);
  return Number.isFinite(n) ? n : "auto";
}

// ---------------------------------------------------------------------------
// Config Form <-> JSON Object Serialization
// ---------------------------------------------------------------------------

function readConfigFromForm() {
  const seedRaw = $("cfg_seed").value.trim() || "42";
  const seedVal = /^-?\d+$/.test(seedRaw) ? Number(seedRaw) : seedRaw;
  return {
    name: $("cfg_name").value.trim() || "auto",
    seed: seedVal,
    preset: $("cfg_preset").value || "auto",
    aesthetic_profile: $("cfg_aesthetic_profile").value,
    phonology: {
      consonant_size: $("p_consonant_size").value,
      laryngeal_series: $("p_laryngeal_series").value,
      fricative_richness: $("p_fricative_richness").value,
      affricates: $("p_affricates").value,
      liquids: $("p_liquids").value,
      secondary_articulation: $("p_secondary_articulation").value,
      vowel_system: $("p_vowel_system").value,
      vowel_length: parseBoolOrAuto($("p_vowel_length").value),
      vowel_nasality: parseBoolOrAuto($("p_vowel_nasality").value),
      diphthongs: $("p_diphthongs").value,
    },
    phonotactics: {
      syllable_complexity: $("pt_syllable_complexity").value,
      onset_clusters: $("pt_onset_clusters").value,
      coda_restriction: $("pt_coda_restriction").value,
      hiatus_strategy: $("pt_hiatus_strategy").value,
      stress: $("pt_stress").value,
      tone: $("pt_tone").value,
      vowel_harmony: $("pt_vowel_harmony").value,
      orthography: $("pt_orthography").value,
      intervocalic_lenition: parseBoolOrAuto($("pt_intervocalic_lenition").value),
      palatalization: parseBoolOrAuto($("pt_palatalization").value),
      allophony_depth: $("pt_allophony_depth").value,
      positional_asymmetry: $("pt_positional_asymmetry").value,
    },
    morphology: {
      morph_type: $("m_morph_type").value,
      inflection_strategy: $("m_inflection_strategy").value,
      stem_modification_rate: parseFloatOrAuto($("m_stem_modification_rate").value),
      stem_mutations: (() => {
        const checked = [...document.querySelectorAll("#m_stem_mutations_grid input[type='checkbox']:checked")].map((cb) => cb.value);
        return checked.length ? checked : "auto";
      })(),
      affix_position: $("m_affix_position").value,
      alignment: $("m_alignment").value,
      case_count: parseIntOrAuto($("m_case_count").value),
      number_system: $("m_number_system").value,
      gender_system: $("m_gender_system").value,
      definiteness: $("m_definiteness").value,
      article_agreement: $("m_article_agreement").value,
      stem_allomorphy: parseBoolOrAuto($("m_stem_allomorphy").value),
      verb_agreement: $("m_verb_agreement").value,
      gendered_pronouns: parseBoolOrAuto($("m_gendered_pronouns").value),
      verb_gender_agreement: $("m_verb_gender_agreement").value,
      tense_system: $("m_tense_system").value,
      aspect_system: $("m_aspect_system").value,
      evidentiality: $("m_evidentiality").value,
      clusivity: parseBoolOrAuto($("m_clusivity").value),
      mood_system: $("m_mood_system").value,
      voice_system: $("m_voice_system").value,
    },
    syntax: {
      word_order: $("s_word_order").value,
      word_order_variation: $("s_word_order_variation").value,
      periphrastic_auxiliaries: $("s_periphrastic_auxiliaries").value,
      ditransitive_alignment: $("s_ditransitive_alignment").value,
      predicative_possession: $("s_predicative_possession").value,
      differential_object_marking: $("s_differential_object_marking").value,
      quirky_dative_subjects: parseBoolOrAuto($("s_quirky_dative_subjects").value),
      numeral_classifiers: $("s_numeral_classifiers").value,
      adpositions: $("s_adpositions").value,
      genitive_order: $("s_genitive_order").value,
      adjective_order: $("s_adjective_order").value,
      demonstrative_order: $("s_demonstrative_order").value,
      relclause_order: $("s_relclause_order").value,
      negation_strategy: $("s_negation_strategy").value,
      polar_question: $("s_polar_question").value,
      possession_marking: $("s_possession_marking").value,
      numeral_base: $("s_numeral_base").value,
      subordination_strategy: $("s_subordination_strategy").value,
      comparative_strategy: $("s_comparative_strategy").value,
      topic_focus_marking: $("s_topic_focus_marking").value,
      split_ergativity: $("s_split_ergativity").value,
      external_sandhi: $("s_external_sandhi").value,
    },
    lexicon: {
      vocab_size: Math.max(500, Math.min(10000, Number($("cfg_vocab_size").value) || 10000)),
      max_derivation_depth: Number($("l_max_derivation_depth").value) || 2,
      target_root_ratio: parseFloatOrAuto($("l_target_root_ratio").value),
      metaphor_profile: $("l_metaphor_profile").value,
      polarity_flip_rate: parseFloatOrAuto($("l_polarity_flip_rate").value),
      use_semantic_graph: $("l_use_semantic_graph").checked,
    },
  };
}

function resetFormToAuto(keepPresetAndSeed = false) {
  const selects = document.querySelectorAll("#sideFormPane select");
  selects.forEach((sel) => {
    if (keepPresetAndSeed && sel.id === "cfg_preset") return;
    if (sel.id === "l_max_derivation_depth") {
      sel.value = "2";
    } else if ([...sel.options].some((o) => o.value === "auto")) {
      sel.value = "auto";
    }
  });
  if (!keepPresetAndSeed) {
    $("cfg_preset").value = "auto";
    $("cfg_name").value = "auto";
  }
  document.querySelectorAll("#m_stem_mutations_grid input[type='checkbox']").forEach((cb) => {
    cb.checked = false;
  });
  $("l_use_semantic_graph").checked = true;
}

function populateFormFromResolvedConfig(cfg) {
  const setSel = (id, val) => {
    const el = $(id);
    if (!el || val === undefined || val === null) return;
    const s = String(val);
    if ([...el.options].some((o) => o.value === s)) el.value = s;
  };
  $("cfg_seed").value = String(cfg.seed ?? 42);
  $("cfg_name").value = "auto";
  setSel("cfg_preset", cfg.preset ?? "auto");
  setSel("cfg_aesthetic_profile", cfg.aesthetic_profile);
  $("cfg_vocab_size").value = cfg.lexicon?.vocab_size ?? 10000;

  const p = cfg.phonology || {};
  setSel("p_consonant_size", p.consonant_size);
  setSel("p_laryngeal_series", p.laryngeal_series);
  setSel("p_fricative_richness", p.fricative_richness);
  setSel("p_affricates", p.affricates);
  setSel("p_liquids", p.liquids);
  setSel("p_secondary_articulation", p.secondary_articulation);
  setSel("p_vowel_system", p.vowel_system);
  setSel("p_vowel_length", p.vowel_length);
  setSel("p_vowel_nasality", p.vowel_nasality);
  setSel("p_diphthongs", p.diphthongs);

  const pt = cfg.phonotactics || {};
  setSel("pt_syllable_complexity", pt.syllable_complexity);
  setSel("pt_onset_clusters", pt.onset_clusters);
  setSel("pt_coda_restriction", pt.coda_restriction);
  setSel("pt_hiatus_strategy", pt.hiatus_strategy);
  setSel("pt_stress", pt.stress);
  setSel("pt_tone", pt.tone);
  setSel("pt_vowel_harmony", pt.vowel_harmony);
  setSel("pt_orthography", pt.orthography);
  setSel("pt_intervocalic_lenition", pt.intervocalic_lenition);
  setSel("pt_palatalization", pt.palatalization);
  setSel("pt_allophony_depth", pt.allophony_depth);
  setSel("pt_positional_asymmetry", pt.positional_asymmetry);

  const m = cfg.morphology || {};
  setSel("m_morph_type", m.morph_type);
  setSel("m_inflection_strategy", m.inflection_strategy);
  if (m.stem_modification_rate !== undefined && m.stem_modification_rate !== "auto") {
    const selRate = $("m_stem_modification_rate");
    const target = Number(m.stem_modification_rate);
    const opts = [...selRate.options].filter((o) => o.value !== "auto");
    let best = opts[0];
    let bestDiff = Infinity;
    for (const o of opts) {
      const diff = Math.abs(Number(o.value) - target);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = o;
      }
    }
    if (best) selRate.value = best.value;
  } else {
    setSel("m_stem_modification_rate", "auto");
  }
  const activeMuts = new Set(Array.isArray(m.stem_mutations) ? m.stem_mutations : []);
  document.querySelectorAll("#m_stem_mutations_grid input[type='checkbox']").forEach((cb) => {
    cb.checked = activeMuts.has(cb.value);
  });
  setSel("m_affix_position", m.affix_position);
  setSel("m_alignment", m.alignment);
  setSel("m_case_count", m.case_count);
  setSel("m_number_system", m.number_system);
  setSel("m_gender_system", m.gender_system);
  setSel("m_definiteness", m.definiteness);
  setSel("m_article_agreement", m.article_agreement);
  setSel("m_stem_allomorphy", m.stem_allomorphy);
  setSel("m_verb_agreement", m.verb_agreement);
  setSel("m_gendered_pronouns", m.gendered_pronouns);
  setSel("m_verb_gender_agreement", m.verb_gender_agreement);
  setSel("m_tense_system", m.tense_system);
  setSel("m_aspect_system", m.aspect_system);
  setSel("m_evidentiality", m.evidentiality);
  setSel("m_clusivity", m.clusivity);
  setSel("m_mood_system", m.mood_system);
  setSel("m_voice_system", m.voice_system);

  const s = cfg.syntax || {};
  setSel("s_word_order", s.word_order);
  setSel("s_word_order_variation", s.word_order_variation);
  setSel("s_periphrastic_auxiliaries", s.periphrastic_auxiliaries);
  setSel("s_ditransitive_alignment", s.ditransitive_alignment);
  setSel("s_predicative_possession", s.predicative_possession);
  setSel("s_differential_object_marking", s.differential_object_marking);
  setSel("s_quirky_dative_subjects", s.quirky_dative_subjects);
  setSel("s_numeral_classifiers", s.numeral_classifiers);
  setSel("s_adpositions", s.adpositions);
  setSel("s_genitive_order", s.genitive_order);
  setSel("s_adjective_order", s.adjective_order);
  setSel("s_demonstrative_order", s.demonstrative_order);
  setSel("s_relclause_order", s.relclause_order);
  setSel("s_negation_strategy", s.negation_strategy);
  setSel("s_polar_question", s.polar_question);
  setSel("s_possession_marking", s.possession_marking);
  setSel("s_numeral_base", s.numeral_base);
  setSel("s_subordination_strategy", s.subordination_strategy);
  setSel("s_comparative_strategy", s.comparative_strategy);
  setSel("s_topic_focus_marking", s.topic_focus_marking);
  setSel("s_split_ergativity", s.split_ergativity);
  setSel("s_external_sandhi", s.external_sandhi);

  const l = cfg.lexicon || {};
  setSel("l_max_derivation_depth", l.max_derivation_depth);
  setSel("l_target_root_ratio", l.target_root_ratio);
  setSel("l_metaphor_profile", l.metaphor_profile);
  if (l.polarity_flip_rate !== undefined && l.polarity_flip_rate !== "auto") {
    const selPol = $("l_polarity_flip_rate");
    const target = Number(l.polarity_flip_rate);
    const opts = [...selPol.options].filter((o) => o.value !== "auto");
    let best = opts[0], bestDiff = Infinity;
    for (const o of opts) {
      const diff = Math.abs(Number(o.value) - target);
      if (diff < bestDiff) { bestDiff = diff; best = o; }
    }
    if (best) selPol.value = best.value;
  } else {
    setSel("l_polarity_flip_rate", "auto");
  }
  $("l_use_semantic_graph").checked = l.use_semantic_graph !== false;
}

// ---------------------------------------------------------------------------
// API Calls & Rendering
// ---------------------------------------------------------------------------

async function generateFromPayload(payload, syncForm = false) {
  $("headerLangName").textContent = "Generating…";
  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      toast("Error: " + (data.detail || "Generation failed"));
      return;
    }
    state.summary = data;
    state.langId = data.lang_id;
    if (syncForm && data.config) {
      populateFormFromResolvedConfig(data.config);
    }
    $("yamlEditor").value = data.config_yaml || "";
    renderLanguage(data);
    loadDictionary(1);
    if (data.lexicon_analytics?.showcase_families?.length) {
      loadFamilyTree(data.lexicon_analytics.showcase_families[0].root_id);
    }
    toast(`Generated ${data.name} (${data.lexicon_analytics.total_words.toLocaleString()} words in ${data.generation_ms} ms)`);
  } catch (err) {
    toast("Network error: " + err.message);
  }
}

function renderLanguage(d) {
  $("headerLangName").textContent = d.name;
  $("headerLangIpa").innerHTML = formatIpaPair(d.endonym_ipa, d.endonym_phonetic);
  const playEndo = $("btnPlayEndonym");
  const endoSpeak = speakTarget(d.endonym_ipa, d.endonym_phonetic);
  if (playEndo && endoSpeak) {
    playEndo.dataset.speakIpa = endoSpeak;
    playEndo.style.display = "";
  }
  $("headerGenTime").textContent = `seed ${d.seed} · ${d.generation_ms} ms`;

  // Export links
  const base = `/api/lang/${d.lang_id}/export`;
  $("btnExportZip").href = `${base}/zip`;
  $("btnExportMd").href = `${base}/markdown`;
  $("btnExportYaml").href = `${base}/yaml`;
  $("btnExportCsv").href = `${base}/csv`;
  $("btnExportJson").href = `${base}/json`;

  // Badges
  $("badgesBar").innerHTML = d.badges
    .map((b, i) => `<span class="badge ${i < 2 ? "badge-accent" : i === 2 ? "badge-teal" : ""}">${esc(b)}</span>`)
    .join("");

  // Populate domain filter dropdown
  const domSel = $("dictDomain");
  domSel.innerHTML = `<option value="">All Domains</option>` +
    (d.domains || []).map((dom) => `<option value="${esc(dom)}">${esc(dom)}</option>`).join("");

  renderSummaryTab(d);
  renderPhrasesTab(d);
  renderAnalyticsAndFamilyChips(d);
  if (typeof refreshCompareSelectors === "function") refreshCompareSelectors();
}

function renderSummaryTab(d) {
  const ph = d.phonology;
  const pt = d.phonotactics;
  const m = d.morphology;
  const s = d.syntax;
  const a = d.lexicon_analytics;
  const met = ph.metrics;

  // KPI cards
  $("kpiGrid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">PHOIBLE Coherence</div>
      <div class="kpi-val">${met.coherence_score}<span style="font-size:13px;color:var(--muted)">/100</span></div>
      <div class="kpi-sub">Feature Economy E = ${met.feature_economy_consonants} · PMI ${met.phoible_mean_pmi >= 0 ? "+" : ""}${met.phoible_mean_pmi}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Vowel Dispersion</div>
      <div class="kpi-val">${met.vowel_dispersion_score}<span style="font-size:13px;color:var(--muted)">/100</span></div>
      <div class="kpi-sub">${ph.consonant_count}C / ${ph.vowel_quality_count}V (ratio ${met.cv_ratio})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Syllable Capacity</div>
      <div class="kpi-val">${pt.bits_per_syllable} <span style="font-size:13px;color:var(--muted)">bits</span></div>
      <div class="kpi-sub">Mean word ${a.mean_chars} chars (${a.mean_syllables} syl)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">WALS Word-Order Harmony</div>
      <div class="kpi-val">${s.wals_harmony_score}<span style="font-size:13px;color:var(--muted)">/100</span></div>
      <div class="kpi-sub">${s.word_order} · ${s.adpositions} · ${s.genitive_order} · ${s.adjective_order}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Semantic Lexicon</div>
      <div class="kpi-val">${a.total_words.toLocaleString()}</div>
      <div class="kpi-sub">${a.num_multiword_families.toLocaleString()} semantic families · ${Math.round(a.root_ratio * 100)}% atomic roots</div>
    </div>
  `;

  $("phonoScoreBadge").textContent = `Aesthetic: ${ph.aesthetic_profile} · Orthography: ${ph.orthography_style}`;
  $("phonoDiagnostics").innerHTML = `<ul class="diag-list">${(met.diagnostics || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;

  // Consonant Table (Place x Manner)
  const placesOrder = ["bilabial","labiodental","dental","alveolar","postalveolar","retroflex","palatal","velar","uvular","pharyngeal","glottal","labial_velar"];
  const mannersOrder = ["plosive","nasal","fricative","affricate","trill","tap","lateral","lateral_fricative","approximant"];
  const activePlaces = placesOrder.filter((pl) => ph.consonants.some((c) => c.place === pl));
  const activeManners = mannersOrder.filter((mn) => ph.consonants.some((c) => c.manner === mn));

  let cHtml = `<table><thead><tr><th>Manner</th>${activePlaces.map((pl) => `<th>${esc(pl.replace("_","-"))}</th>`).join("")}</tr></thead><tbody>`;
  for (const mn of activeManners) {
    cHtml += `<tr><td><strong>${esc(mn.replace("_"," "))}</strong></td>`;
    for (const pl of activePlaces) {
      const segs = ph.consonants.filter((c) => c.manner === mn && c.place === pl);
      cHtml += `<td>${segs.map((c) => `<span class="phoneme-cell playable" data-speak-ipa="/${esc(c.ipa)}a/" title="Click to hear /${esc(c.ipa)}a/"><span class="p-ipa">${esc(c.ipa)}</span><span class="p-orth">⟨${esc(c.ortho)}⟩</span></span>`).join("") || '<span style="color:#4a556c">—</span>'}</td>`;
    }
    cHtml += `</tr>`;
  }
  cHtml += `</tbody></table>`;
  $("consonantTableWrap").innerHTML = cHtml;

  // Vowels
  const heightsOrder = ["close", "near_close", "close_mid", "mid", "open_mid", "open"];
  const backsOrder = ["front", "central", "back"];
  let vHtml = `<div class="table-wrap"><table><thead><tr><th>Height</th><th>Front</th><th>Central</th><th>Back</th></tr></thead><tbody>`;
  for (const h of heightsOrder) {
    const rowVs = ph.vowels.filter((v) => v.height === h);
    if (!rowVs.length) continue;
    vHtml += `<tr><td><strong>${esc(h.replace("_","-"))}</strong></td>`;
    for (const bk of backsOrder) {
      const segs = rowVs.filter((v) => v.backness === bk);
      vHtml += `<td>${segs.map((v) => `<span class="phoneme-cell playable" data-speak-ipa="/${esc(v.ipa)}/" title="Click to hear /${esc(v.ipa)}/"><span class="p-ipa">${esc(v.ipa)}</span><span class="p-orth">⟨${esc(v.ortho)}⟩</span></span>`).join("") || '<span style="color:#4a556c">—</span>'}</td>`;
    }
    vHtml += `</tr>`;
  }
  vHtml += `</tbody></table></div>`;
  const extras = [];
  if (ph.long_vowels?.length) extras.push(`<strong>Long vowels:</strong> ${ph.long_vowels.map((x) => `<span class="ipa">${esc(x.ipa)}</span> ⟨${esc(x.ortho)}⟩`).join(", ")}`);
  if (ph.nasal_vowels?.length) extras.push(`<strong>Nasal vowels:</strong> ${ph.nasal_vowels.map((x) => `<span class="ipa">${esc(x.ipa)}</span> ⟨${esc(x.ortho)}⟩`).join(", ")}`);
  if (ph.diphthongs?.length) extras.push(`<strong>Diphthongs:</strong> ${ph.diphthongs.map((x) => `<span class="ipa">${esc(x.ipa)}</span> ⟨${esc(x.ortho)}⟩`).join(", ")}`);
  if (extras.length) vHtml += `<div style="margin-top:8px; font-size:12.5px;">${extras.join("<br/>")}</div>`;
  $("vowelSummaryWrap").innerHTML = vHtml;

  // Phonotactics
  const activeRules = Object.entries(pt.rules).filter(([, v]) => v).map(([k]) => k.replaceAll("_", " "));
  $("phonotacticsWrap").innerHTML = `
    <table>
      <tr><td><strong>Syllable Complexity</strong></td><td>${esc(pt.syllable_complexity)} (${pt.bits_per_syllable} bits/syl)</td></tr>
      <tr><td><strong>Onset Clusters</strong></td><td>${esc(pt.onset_clusters)} (SSP MSD=${pt.min_sonority_distance}) ${pt.sample_onset_clusters?.length ? `<br/><span class="ipa">${pt.sample_onset_clusters.slice(0,12).join(", ")}</span>` : ""}</td></tr>
      <tr><td><strong>Codas</strong></td><td>${esc(pt.coda_restriction)} ${pt.sample_codas?.length ? `<br/><span class="ipa">${pt.sample_codas.slice(0,14).join(", ")}</span>` : ""}</td></tr>
      <tr><td><strong>Stress / Tone</strong></td><td>Stress: <strong>${esc(pt.stress)}</strong> · Tone: <strong>${esc(pt.tone)}</strong> ${pt.tones?.length ? `(${pt.tones.join(", ")})` : ""}</td></tr>
      <tr><td><strong>Vowel Harmony</strong></td><td><strong>${esc(pt.vowel_harmony)}</strong> ${pt.neutral_vowels?.length ? `(neutral: ${pt.neutral_vowels.join(", ")})` : ""}</td></tr>
      <tr><td><strong>Hiatus</strong></td><td>${esc(pt.hiatus_strategy)}</td></tr>
      <tr><td><strong>Active Sandhi</strong></td><td>${activeRules.length ? activeRules.map((r) => `<span class="badge">${esc(r)}</span>`).join(" ") : "minimal"}</td></tr>
    </table>
  `;

  // 2b. Surface Allophony (/Phonemic/ -> [Phonetic]) & Positional Asymmetries
  const alloRules = pt.allophonic_rules || [];
  const pp = pt.positional_profile || {};
  const alloBadge = $("allophonyBadge");
  if (alloBadge) {
    alloBadge.textContent = `${alloRules.length} allophonic rule${alloRules.length === 1 ? "" : "s"} · ${pp.asymmetry_level || pt.positional_asymmetry || "moderate"} positional asymmetry`;
  }
  const alloWrap = $("allophonyWrap");
  if (alloWrap) {
    const posEx = pp.examples || {};
    const renderPosExamples = (arr) =>
      arr?.length
        ? `<div style="margin-top:6px;">${arr.map((e) => `<span class="allo-ex-pill"><strong>${esc(e.word)}</strong> ${formatIpaPair(e.phonemic, e.phonetic)} ${ipaBtn(speakTarget(e.phonemic, e.phonetic))}</span>`).join("")}</div>`
        : "";

    let posHtml = `
      <div class="pos-asym-grid">
        <div class="pos-asym-box">
          <div class="pos-asym-title">Word-Initial Edge (#_)</div>
          <div><strong>${pp.initial_onset_count ?? pt.num_valid_onsets}</strong> legal onsets</div>
          ${pp.initial_only_clusters?.length ? `<div style="margin-top:4px;">Initial-only appendices: <span class="ipa">${pp.initial_only_clusters.map((c) => `#${esc(c)}-`).join(", ")}</span></div>` : `<div style="margin-top:4px;color:var(--muted);">No initial-only appendices</div>`}
          ${pp.initial_bans?.length ? `<div style="margin-top:3px;">Bans: ${pp.initial_bans.map((b) => `<span class="badge">${esc(b)}</span>`).join(" ")}</div>` : ""}
          ${renderPosExamples(posEx.initial_only_clusters)}
        </div>
        <div class="pos-asym-box">
          <div class="pos-asym-title">Word-Medial Interior (V_V / C.C)</div>
          <div><strong>${pp.medial_onset_count ?? pt.num_valid_onsets}</strong> onsets · <strong>${pp.medial_coda_count ?? pt.num_valid_codas}</strong> codas</div>
          <div style="margin-top:4px;color:var(--muted);">Pure SSP onsets; lighter sonorant-biased medial codas keep syllable contacts fluid.</div>
          ${renderPosExamples(posEx.medial_only_ng)}
        </div>
        <div class="pos-asym-box">
          <div class="pos-asym-title">Word-Final Edge (_#)</div>
          <div><strong>${pp.final_coda_count ?? pt.num_valid_codas}</strong> legal codas · <code>${esc(pp.final_coda_style || pt.coda_restriction)}</code></div>
          ${pp.final_only_clusters?.length ? `<div style="margin-top:4px;">Final-only clusters: <span class="ipa">${pp.final_only_clusters.slice(0, 10).map((c) => `-${esc(c)}#`).join(", ")}</span></div>` : ""}
          ${pp.final_bans?.length ? `<div style="margin-top:3px;">Bans: ${pp.final_bans.map((b) => `<span class="badge">${esc(b)}</span>`).join(" ")}</div>` : ""}
          ${renderPosExamples(posEx.final_only_clusters)}
        </div>
      </div>
    `;

    let rulesHtml = "";
    if (alloRules.length) {
      rulesHtml = `
        <div class="table-wrap">
          <table>
            <thead><tr><th>Allophonic Rule</th><th>Formal Notation</th><th>Environment &amp; Parallels</th><th>Live Lexicon Realizations (🔊 plays [surface])</th></tr></thead>
            <tbody>
              ${alloRules.map((r) => `
                <tr>
                  <td>
                    <strong>${esc(r.name)}</strong>
                    ${r.cross_word ? `<br/><span class="badge badge-teal" style="margin-top:3px;">+ connected speech</span>` : ""}
                  </td>
                  <td><code class="ipa-surface">${esc(r.notation)}</code></td>
                  <td style="font-size:12px;">
                    ${esc(r.environment)}
                    <div style="color:var(--muted);font-size:11px;margin-top:2px;">Parallels: ${esc(r.parallels)}</div>
                  </td>
                  <td>
                    ${(r.examples || []).length
                      ? r.examples.map((e) => `
                          <div class="allo-ex-pill">
                            <strong>${esc(e.word)}</strong>
                            <span style="color:var(--muted);">‘${esc(e.gloss)}’</span>
                            ${formatIpaPair(e.phonemic, e.phonetic)}
                            ${ipaBtn(speakTarget(e.phonemic, e.phonetic))}
                          </div>
                        `).join("")
                      : `<span style="color:var(--muted);font-size:11.5px;">Active on inflected / connected forms</span>`
                    }
                  </td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    } else {
      rulesHtml = `<p style="color:var(--muted);font-size:12.5px;margin:0;">Surface allophony is set to <strong>none</strong> — surface <code>[...]</code> realizations match underlying <code>/.../</code> phonemes 1-to-1.</p>`;
    }
    alloWrap.innerHTML = posHtml + rulesHtml;
  }

  // Syntax
  const pcEntries = Object.entries(s.prep_article_contractions || {});
  const pcRow = pcEntries.length
    ? `<tr><td><strong>Prep+DEF Fusion</strong></td><td>${pcEntries.slice(0, 6).map(([k, v]) => `<span class="badge">${esc(k)} → <strong>${esc(v)}</strong></span>`).join(" ")}</td></tr>`
    : "";
  const auxEntries = Object.entries(s.auxiliaries || {});
  const nfEntries = Object.entries(s.nonfinite_forms || {});
  const auxRow = (s.periphrastic_auxiliaries && s.periphrastic_auxiliaries !== "none" && auxEntries.length)
    ? `<tr><td><strong>Auxiliaries &amp; Brace</strong></td><td><span class="badge badge-teal">${esc(s.periphrastic_auxiliaries)}</span> (${esc(s.auxiliary_order)})<br/>` +
      auxEntries.map(([k, v]) => `<span class="badge">${esc(k)}: <strong>${esc(v)}</strong></span>`).join(" ") +
      (nfEntries.length ? `<br/><span style="font-size:11.5px;color:var(--muted);">Non-finite: ${nfEntries.map(([k, v]) => `${esc(k.toUpperCase())} <code>${esc(v)}</code>`).join(" · ")}</span>` : "") +
      `</td></tr>`
    : "";
  $("syntaxWrap").innerHTML = `
    <table>
      <tr><td><strong>Clause Order</strong></td><td><code>${esc(s.clause_template)}</code> ${s.word_order_variation && s.word_order_variation !== "none" ? `<span class="badge badge-accent">${esc(s.word_order_variation)}</span>` : ""}</td></tr>
      ${auxRow}
      <tr><td><strong>NP Template</strong></td><td><code>${esc(s.np_template)}</code></td></tr>
      <tr><td><strong>Compounds</strong></td><td>${esc(s.compound_order)}</td></tr>
      <tr><td><strong>Negation</strong></td><td>${esc(s.negation_strategy)} (<span class="word-em">${esc(s.negation_form)}</span>)</td></tr>
      <tr><td><strong>Polar Question</strong></td><td>${esc(s.polar_question)} (<span class="word-em">${esc(s.question_form)}</span>)</td></tr>
      <tr><td><strong>Copula &amp; Poss.</strong></td><td>Copula: ${esc(s.copula_strategy)} · Poss: ${esc(s.possession_marking)} ${s.alienable_distinction ? `(±alienable${s.alienable_poss_marker ? `, POSS.AL <code>${esc(s.alienable_poss_marker)}</code>` : ""})` : ""}</td></tr>
      <tr><td><strong>Agreement &amp; Pro-Drop</strong></td><td>Adj agr: ${esc(s.adjective_agreement)} · Pro-drop: ${s.pro_drop ? "yes" : "no"}</td></tr>
      <tr><td><strong>Discourse &amp; Subord.</strong></td><td><strong>${esc(s.subordination_strategy || "complementizer")}</strong> · Comp: ${esc(s.comparative_strategy || "particle_standard")} · Info: ${esc(s.topic_focus_marking || "none")}</td></tr>
      <tr><td><strong>Split Erg. &amp; Sandhi</strong></td><td>Split-ERG: ${esc(s.split_ergativity || "none")} · External Sandhi: <strong>${esc(s.external_sandhi || "none")}</strong></td></tr>
      <tr><td><strong>Ditrans. &amp; “Have”</strong></td><td>Ditransitive (105A): <strong>${esc(s.ditransitive_alignment || "indirective_dative")}</strong> · “Have” (117A): <strong>${esc(s.predicative_possession || "have_verb")}</strong> · Exist: <span class="word-em">${esc(s.existential_verb || "")}</span>${s.indefinite_subj ? ` · “One”: <span class="word-em">${esc(s.indefinite_subj)}</span>` : ""}</td></tr>
      <tr><td><strong>DOM &amp; Quirky DAT</strong></td><td>DOM: <strong>${esc(s.differential_object_marking || "none")}</strong>${s.dom_marker ? ` (<code>${esc(s.dom_marker)}</code>)` : ""} · Quirky Dative Subjects: <strong>${s.quirky_dative_subjects ? "yes (Experiencer DAT)" : "no"}</strong></td></tr>
      <tr><td><strong>Classifiers (55A)</strong></td><td><strong>${esc(s.numeral_classifiers || "none")}</strong>${s.classifier_inventory && Object.keys(s.classifier_inventory).length ? ` — ${Object.entries(s.classifier_inventory).map(([k, v]) => `<span class="badge">${esc(k)}: <strong>${esc(v)}</strong></span>`).join(" ")}` : ""}</td></tr>
      ${pcRow}
      <tr><td><strong>Numeral Base</strong></td><td><strong>${esc(s.numeral_base)}</strong></td></tr>
    </table>
    <ul class="diag-list">${(s.harmony_notes || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
  `;

  // Morphology meta
  const mutRulesHtml = (m.stem_mutation_rules || []).length
    ? `<div style="margin-top:8px; display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
        <span style="font-size:11.5px; color:var(--muted); font-weight:600;">Stem Modifications:</span>
        ${m.stem_mutation_rules.map((r) => `<span class="badge badge-accent" title="${esc(r.desc)} (${esc(r.citation)})">${esc(r.name)}</span>`).join("")}
      </div>`
    : "";
  const defParEntries = Object.entries(m.definite_paradigm || {});
  const defParHtml = defParEntries.length
    ? `<div style="margin-top:6px; display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
        <span style="font-size:11.5px; color:var(--muted); font-weight:600;">Agreeing Definite Forms:</span>
        ${defParEntries.slice(0, 12).map(([k, v]) => `<span class="badge">${esc(k)}: <strong>${esc(v)}</strong></span>`).join("")}
      </div>`
    : "";
  const irregPlEntries = Object.entries(m.irregular_plurals || {});
  const supCompEntries = Object.entries(m.suppletive_comparatives || {});
  const supHtml = (irregPlEntries.length || supCompEntries.length)
    ? `<div style="margin-top:6px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; font-size:12px; color:var(--muted);">
        ${irregPlEntries.length ? `<span><strong>Irregular Plurals:</strong> ${irregPlEntries.map(([k, v]) => `<em>${esc(k)}</em>→<span class="word-em">${esc(v)}</span>`).join(", ")}</span>` : ""}
        ${supCompEntries.length ? `<span><strong>Suppletive Degrees:</strong> ${supCompEntries.map(([k, v]) => `<em>${esc(k)}</em>→<span class="word-em">${esc(v.comp || "")}/${esc(v.sup || "")}</span>`).join(", ")}</span>` : ""}
      </div>`
    : "";
  const syncHtml = (m.syncretism_notes || []).length
    ? `<div style="margin-top:6px; display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
        <span style="font-size:11.5px; color:var(--muted); font-weight:600;">Syncretism:</span>
        ${m.syncretism_notes.map((n) => `<span class="badge">${esc(n)}</span>`).join("")}
      </div>`
    : "";
  $("morphMetaWrap").innerHTML = `
    <div style="display:flex; flex-wrap:wrap; gap:10px; font-size:12.5px;">
      <span><strong>Type:</strong> ${esc(m.morph_type)}</span>
      <span><strong>Inflection:</strong> ${esc(m.inflection_strategy)} (${Math.round((m.stem_modification_rate || 0) * 100)}% stem variation)</span>
      <span><strong>Affixes:</strong> ${esc(m.affix_position)}</span>
      <span><strong>Locus:</strong> ${esc(m.locus_of_marking)}</span>
      <span><strong>Alignment:</strong> ${esc(m.alignment)}</span>
      <span><strong>Genders:</strong> ${m.genders?.length ? esc(m.genders.join(", ")) : "none"}</span>
      <span><strong>Definiteness:</strong> ${esc(m.definiteness)} ${m.definite_marker ? `(${esc(m.definite_marker)})` : ""} · <em>${esc(m.article_agreement || "invariant")}</em></span>
      <span><strong>V/C Allomorphy:</strong> ${m.stem_allomorphy ? "yes" : "no"}</span>
      <span><strong>Verb Agreement:</strong> ${esc(m.verb_agreement)} · Gender: <em>${esc(m.verb_gender_agreement || "none")}</em> ${m.clusivity ? "(+Clusivity)" : ""}</span>
      <span><strong>3SG Pronouns:</strong> ${m.gendered_pronouns ? "gendered (he/she/it)" : "neutral (3SG)"}</span>
      <span><strong>Evidentiality:</strong> ${m.evidentials?.length ? esc(m.evidentials.join(", ")) : "none"}</span>
    </div>
    ${mutRulesHtml}
    ${defParHtml}
    ${supHtml}
    ${syncHtml}
  `;

  // Noun Declension (with gender/class switcher chips when multiple genders/classes exist!)
  const ndList = d.paradigms.noun_declensions || [];
  if (ndList.length) {
    const renderOneDecl = (idx) => {
      const nd = ndList[idx] || ndList[0];
      const chips = ndList.length > 1
        ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;">` +
          ndList.map((item, i) => `<button class="chip ${i === idx ? "active" : ""}" data-ndidx="${i}">${esc(item.gloss)}${item.gender ? ` (${esc(item.gender)})` : ` (Class ${item.decl_class})`}</button>`).join("") +
          `</div>`
        : "";
      let html = chips;
      html += `<p style="margin:0 0 6px;font-size:12.5px;color:var(--muted);"><em>${esc(nd.gloss)}</em> (<span class="word-em">${esc(nd.stem_ortho)}</span> <span class="ipa">${esc(nd.stem_ipa)}</span>${nd.gender ? `, <strong>${esc(nd.gender)}</strong>` : ""}, Class ${nd.decl_class})</p>`;
      html += `<table><thead><tr><th>Case</th>${nd.numbers.map((n) => `<th>${esc(n)}</th>`).join("")}</tr></thead><tbody>`;
      for (const r of nd.rows) {
        html += `<tr><td><strong>${esc(r.case)}</strong> <span style="color:var(--muted);font-size:11px;">${esc(r.case_name)}</span></td>`;
        for (const n of nd.numbers) {
          const cell = r.forms[n];
          const surf = speakTarget(cell.ipa, cell.phonetic_ipa);
          const surfNote = ipaDiffers(cell.ipa, cell.phonetic_ipa) ? ` <span class="ipa-surface" style="font-size:11px;">${esc(cell.phonetic_ipa)}</span>` : "";
          html += `<td><span class="word-em">${esc(cell.ortho)}</span> ${ipaBtn(surf)}<br/><span class="seg-txt">${esc(cell.seg)}</span>${surfNote}</td>`;
        }
        html += `</tr>`;
      }
      html += `</tbody></table>`;
      $("nounDeclWrap").innerHTML = html;
      $("nounDeclWrap").querySelectorAll("button[data-ndidx]").forEach((btn) => {
        btn.addEventListener("click", () => renderOneDecl(Number(btn.dataset.ndidx)));
      });
    };
    renderOneDecl(0);
  }

  // Verb Conjugation
  const vc = d.paradigms.verb_conjugation;
  if (vc) {
    let html = `<p style="margin:0 0 6px;font-size:12.5px;color:var(--muted);"><em>to ${esc(vc.gloss)}</em> (<span class="word-em">${esc(vc.stem_ortho)}</span> <span class="ipa">${esc(vc.stem_ipa)}</span> ${ipaBtn(vc.stem_ipa)})</p>`;
    html += `<table><thead><tr><th>Person</th>${vc.tenses.map((t) => `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>`;
    for (const r of vc.rows) {
      html += `<tr><td><strong>${esc(r.person)}</strong></td>`;
      for (const t of vc.tenses) {
        const cell = r.forms[t];
        const surf = speakTarget(cell.ipa, cell.phonetic_ipa);
        const surfNote = ipaDiffers(cell.ipa, cell.phonetic_ipa) ? ` <span class="ipa-surface" style="font-size:11px;">${esc(cell.phonetic_ipa)}</span>` : "";
        html += `<td><span class="word-em">${esc(cell.ortho)}</span> ${ipaBtn(surf)}<br/><span class="seg-txt">${esc(cell.seg)}</span>${surfNote}</td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    $("verbConjWrap").innerHTML = html;

    if (vc.tame_showcase?.length) {
      $("tameShowcaseWrap").innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:6px;">` +
        vc.tame_showcase.map((x) => `<span class="badge"><strong>${esc(x.label)}</strong>: ${esc(x.ortho)} <span class="gloss-txt">(${esc(x.gloss)})</span> ${ipaBtn(speakTarget(x.ipa, x.phonetic_ipa))}</span>`).join("") +
        `</div>`;
    } else {
      $("tameShowcaseWrap").innerHTML = "";
    }
  }

  // Pronouns
  const pr = d.paradigms.pronouns;
  if (pr) {
    let html = `<table><thead><tr><th>Person</th>${pr.cases.map((c) => `<th>${esc(c)}</th>`).join("")}<th>Poss. Affix</th></tr></thead><tbody>`;
    for (const r of pr.rows) {
      html += `<tr><td><strong>${esc(r.person)}</strong></td>`;
      for (const c of pr.cases) {
        const pc = r.cases[c];
        html += `<td><span class="word-em">${esc(pc.ortho)}</span> ${formatIpaPair(pc.ipa, pc.phonetic_ipa)} ${ipaBtn(speakTarget(pc.ipa, pc.phonetic_ipa))}</td>`;
      }
      html += `<td><code>${esc(r.possessive_affix)}</code></td></tr>`;
    }
    html += `</tbody></table>`;
    $("pronounTableWrap").innerHTML = html;
  }

  // Valency-Changing Verb Morphology & Derived Verb Families
  const valWrap = $("valencyWrap");
  if (valWrap) {
    const vOps = m.valency_operators || [];
    const vExs = a.valency_examples || [];
    const tameByVoice = Object.fromEntries((vc?.tame_showcase || []).filter((x) => x.category === "Voice").map((x) => [x.label, x]));
    if (!vOps.length) {
      valWrap.innerHTML = `<p style="color:var(--muted);font-size:12.5px;margin:0;">Active-only voice system (<code>active_only</code>) — valency changes are expressed analytically or lexically.</p>`;
    } else {
      const opRows = vOps.map((op) => {
        const conj = tameByVoice[op.code];
        const conjHtml = conj
          ? `<span class="word-em">${esc(conj.ortho)}</span> <span class="gloss-txt">(${esc(conj.gloss)})</span> ${ipaBtn(speakTarget(conj.ipa, conj.phonetic_ipa))}`
          : "—";
        const lexHits = vExs.filter((x) => x.voice === op.code).slice(0, 3);
        const lexHtml = lexHits.length
          ? lexHits.map((x) => `<div class="allo-ex-pill"><em>${esc(x.base)}</em> (${esc(x.base_ortho)}) → <strong>${esc(x.ortho)}</strong> <em>${esc(x.gloss)}</em> <span class="gloss-txt">[${esc(x.morpheme_gloss)}]</span> ${ipaBtn(speakTarget(x.ipa, x.phonetic_ipa))}</div>`).join("")
          : `<span style="color:var(--muted);font-size:11.5px;">Productive in clauses &amp; Composer</span>`;
        return `
          <tr>
            <td><span class="badge ${op.delta === "+1" ? "badge-accent" : "badge-teal"}">${esc(op.code)} (${esc(op.delta)})</span><br/><strong style="font-size:12px;">${esc(op.name)}</strong></td>
            <td><code>${esc(op.marker)}</code></td>
            <td style="font-size:12px;color:var(--muted);">${esc(op.role_shift)}</td>
            <td>${conjHtml}</td>
            <td>${lexHtml}</td>
          </tr>
        `;
      }).join("");
      valWrap.innerHTML = `
        <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
          <strong>Haspelmath (1993) Orientation:</strong> <span class="badge">${esc(m.valency_orientation || "causative_dominant")}</span>
          · <strong>Voice System:</strong> <code>${esc(m.voice_system)}</code> (${vOps.length} valency operators · ${vExs.length} lexicalized verb families)
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Operator</th><th>Marker</th><th>Argument / Case Shift</th><th>On ‘${esc(vc?.gloss || "verb")}’</th><th>Derived Verb Families in Lexicon</th></tr></thead>
            <tbody>${opRows}</tbody>
          </table>
        </div>
      `;
    }
  }

  // Derivations
  const derivs = d.paradigms.derivations || [];
  let dHtml = `<table><thead><tr><th>Operator</th><th>Meaning</th><th>Affix</th><th>Live Lexicon Examples</th></tr></thead><tbody>`;
  for (const op of derivs) {
    const exs = op.samples.map((x) => `<em>${esc(x.base_gloss)}</em> (${esc(x.base_ortho)}) → <span class="word-em">${esc(x.derived_ortho)}</span> <em>${esc(x.derived_gloss)}</em> <span class="seg-txt">[${esc(x.segmented)}]</span>`).join("<br/>");
    dHtml += `<tr><td><span class="badge badge-teal">${esc(op.operator)}</span></td><td style="font-size:12px;color:var(--muted);">${esc(op.description)}</td><td><code>${esc(op.affixes.join(", "))}</code></td><td>${exs}</td></tr>`;
  }
  dHtml += `</tbody></table>`;
  $("derivTableWrap").innerHTML = dHtml;

  // Compounds & Colexifications
  $("compoundTableWrap").innerHTML = `<table><thead><tr><th>English</th><th>Compound</th><th>Breakdown</th></tr></thead><tbody>` +
    (d.paradigms.compounds || []).map((c) => `<tr><td>${esc(c.gloss)}</td><td><span class="word-em">${esc(c.ortho)}</span></td><td><span class="seg-txt">${esc(c.segmented)}</span> <span class="gloss-txt">(${esc(c.morpheme_gloss)})</span></td></tr>`).join("") +
    `</tbody></table>`;

  $("colexTableWrap").innerHTML = `<table><thead><tr><th>Shared Form</th><th>IPA</th><th>Colexified Meanings</th></tr></thead><tbody>` +
    (d.paradigms.colexifications || []).map((c) => `<tr><td><span class="word-em">${esc(c.word_ortho)}</span></td><td><span class="ipa">${esc(c.ipa)}</span></td><td><em>${esc(c.concept_a)}</em> ↔ <em>${esc(c.concept_b)}</em></td></tr>`).join("") +
    `</tbody></table>`;

  // Conceptual Metaphors, Competing Compounds, Size/Intensity & Polarity Flips
  const semWrap = $("semanticLinksWrap");
  if (semWrap) {
    const pillList = (items, emptyTxt) =>
      items?.length
        ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;">` +
          items.map((x) => `<span class="badge"><em>${esc(x.gloss)}</em> = <strong>${esc(x.ortho)}</strong> <span class="gloss-txt">(${esc(x.morpheme_gloss)})</span>${x.inverted ? ' <span style="color:var(--accent);">⇄</span>' : ""}</span>`).join("") +
          `</div>`
        : `<span style="font-size:12px;color:var(--muted);">${esc(emptyTxt)}</span>`;
    semWrap.innerHTML = `
      <div style="font-size:12.5px;margin-bottom:8px;display:flex;flex-wrap:wrap;gap:10px;">
        <span><strong>Metaphor Profile:</strong> <span class="badge badge-accent">${esc(a.metaphor_profile || "auto")}</span> ${esc(a.metaphor_label || "")}</span>
        <span><strong>Seat of Emotion:</strong> <code>${esc(a.seat_of_emotion || "heart")}</code></span>
        <span><strong>Time Orientation:</strong> <code>${esc(a.time_orientation || "future_ahead")}</code></span>
      </div>
      <div class="two-col">
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;">Cultural Metaphors</div>
          ${pillList(a.metaphor_examples, "none")}
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin-top:10px;">Diminutive &amp; Augmentative Links</div>
          ${pillList(a.size_intensity_examples, "none")}
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;">Cross-Linguistic Compounds (Urban 2012)</div>
          ${pillList(a.competing_compound_examples, "none")}
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin-top:10px;">Polarity-Flipped Antonyms (⇄ = inverted pole)</div>
          ${pillList(a.polarity_examples, "none")}
        </div>
      </div>
    `;
  }

  // Numerals
  const nums = d.paradigms.numerals;
  $("numeralWrap").innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:8px;">` +
    (nums?.rows || []).map((r) => `<span class="phoneme-cell"><strong style="color:var(--muted);">${esc(r.gloss)}</strong> <span class="p-orth">${esc(r.ortho)}</span> <span class="gloss-txt">${esc(r.morpheme_gloss)}</span></span>`).join("") +
    `</div>`;
}

function renderExampleCard(ex) {
  const surf = speakTarget(ex.ipa, ex.phonetic_ipa);
  return `
    <div class="example-card">
      <div class="example-cat" style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <span>${esc(ex.category)}</span>
        ${ipaBtn(surf, false, "Listen")}
      </div>
      <div class="example-ortho">${esc(ex.ortho)}</div>
      <div class="example-ipa">${formatIpaPair(ex.ipa, ex.phonetic_ipa)}</div>
      <div class="example-seg">${esc(ex.segmented)}</div>
      <div class="example-gloss">${esc(ex.gloss)}</div>
      <div class="example-eng">“${esc(ex.english)}”</div>
    </div>
  `;
}

function renderPhrasesTab(d) {
  $("examplesList").innerHTML = (d.examples || []).map(renderExampleCard).join("");
  if (state.langId && $("translatorInput")?.value?.trim()) {
    translateCurrentPassage();
  }
}

async function loadSamplePassages() {
  try {
    const res = await fetch("/api/sample-passages");
    if (!res.ok) return;
    const data = await res.json();
    const wrap = $("samplePassageChips");
    if (!wrap) return;
    wrap.innerHTML = (data.passages || []).map((p, idx) =>
      `<button class="chip" data-pidx="${idx}">📜 ${esc(p.title)}</button>`
    ).join("");
    wrap.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = data.passages[Number(btn.dataset.pidx)];
        if (p) {
          $("translatorInput").value = p.text;
          translateCurrentPassage();
        }
      });
    });
  } catch (_) {}
}

async function translateCurrentPassage() {
  if (!state.langId) return;
  const text = $("translatorInput")?.value?.trim();
  if (!text) return;
  const out = $("translatorOutput");
  const meta = $("translatorMeta");
  try {
    const res = await fetch(`/api/lang/${encodeURIComponent(state.langId)}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (meta) meta.textContent = d.detail || "Translation error";
      return;
    }
    const prof = d.discourse_profile || {};
    if (meta) {
      meta.innerHTML = `<strong>${esc(prof.word_order || "")}</strong>` +
        (prof.word_order_variation && prof.word_order_variation !== "none" ? ` · <code>${esc(prof.word_order_variation)}</code>` : "") +
        ` · Subord: <code>${esc(prof.subordination || "")}</code> · Comp: <code>${esc(prof.comparative || "")}</code>` +
        (prof.split_ergativity && prof.split_ergativity !== "none" ? ` · Split-ERG: <code>${esc(prof.split_ergativity)}</code>` : "") +
        (prof.external_sandhi && prof.external_sandhi !== "none" ? ` · Sandhi: <code>${esc(prof.external_sandhi)}</code>` : "");
    }
    const oovNote = (d.unknown_words || []).length
      ? `<div style="margin-top:6px; font-size:11.5px; color:var(--muted);">Proper nouns / OOV preserved: ${d.unknown_words.map((w) => `<code>${esc(w)}</code>`).join(", ")}</div>`
      : "";
    const sentsHtml = (d.sentences || []).map((s) => renderExampleCard({
      category: s.structure || s.category || "Clause",
      ortho: s.ortho,
      ipa: s.ipa,
      phonetic_ipa: s.phonetic_ipa,
      segmented: s.segmented,
      gloss: s.gloss,
      english: s.english,
    })).join("");
    const fullPlay = speakTarget(d.full_ipa, d.full_phonetic_ipa);
    const fullSurfRow = ipaDiffers(d.full_ipa, d.full_phonetic_ipa)
      ? `<div class="ipa-surface" style="margin-top:2px; font-size:12px;">${esc(d.full_phonetic_ipa)}</div>`
      : "";
    out.innerHTML = `
      <div style="padding:12px 14px; border-radius:9px; border:1px solid rgba(224,176,92,.35); background:rgba(224,176,92,.06); margin-bottom:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:4px;">
          <div style="font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--accent); font-weight:700;">Full Translated Passage (${esc(state.summary?.name || "")})</div>
          ${ipaBtn(fullPlay, false, "Play Passage")}
        </div>
        <div style="font-size:17px; font-weight:600; color:#f4f7ff; line-height:1.55;">${esc(d.full_ortho)}</div>
        <div class="ipa" style="margin-top:4px; font-size:12px; opacity:.85;">${esc(d.full_ipa)}</div>
        ${fullSurfRow}
        ${oovNote}
      </div>
      <div class="examples-grid">${sentsHtml}</div>
    `;
  } catch (err) {
    if (meta) meta.textContent = "Error: " + err.message;
  }
}

// ---------------------------------------------------------------------------
// Dictionary Search & Word Etymology Inspector
// ---------------------------------------------------------------------------

async function loadDictionary(page = 1) {
  if (!state.langId) return;
  state.dictPage = page;
  const params = new URLSearchParams({
    q: $("dictSearch").value.trim(),
    pos: $("dictPos").value,
    origin: $("dictOrigin").value,
    domain: $("dictDomain").value,
    page: String(page),
    page_size: String(state.dictPageSize),
  });
  const res = await fetch(`/api/lang/${state.langId}/dictionary?${params}`);
  const data = await res.json();
  state.dictTotal = data.total;
  $("dictTotalBadge").textContent = `${data.total.toLocaleString()} matches`;

  const tbody = $("dictTableBody");
  tbody.innerHTML = data.items.map((w) => `
    <tr class="clickable-row" data-wid="${esc(w.id)}">
      <td style="color:var(--muted);">${w.rank}</td>
      <td><strong>${esc(w.gloss)}</strong></td>
      <td><span class="word-em">${esc(w.ortho)}</span></td>
      <td>${formatIpaPair(w.ipa, w.phonetic_ipa)} ${ipaBtn(speakTarget(w.ipa, w.phonetic_ipa))}</td>
      <td><code>${esc(w.pos)}</code></td>
      <td><span class="origin-pill origin-${esc(w.origin)}">${esc(w.origin)}</span></td>
      <td><span class="seg-txt">${esc(w.segmented)}</span> <span class="gloss-txt">(${esc(w.morpheme_gloss)})</span></td>
      <td style="color:var(--muted);font-size:12px;">${esc(w.def)}</td>
    </tr>
  `).join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => openWordModal(tr.dataset.wid));
  });

  const maxPage = Math.max(1, Math.ceil(data.total / state.dictPageSize));
  $("dictPageInfo").textContent = `Page ${page} of ${maxPage} (${data.total.toLocaleString()} entries)`;
  $("btnDictPrev").disabled = page <= 1;
  $("btnDictNext").disabled = page >= maxPage;
}

async function openWordModal(wordId) {
  if (!state.langId) return;
  const res = await fetch(`/api/lang/${state.langId}/word/${encodeURIComponent(wordId)}`);
  if (!res.ok) return;
  const w = await res.json();
  $("wmWord").textContent = `${w.ortho} — "${w.gloss}"`;
  $("wmIpa").innerHTML = `${formatIpaPair(w.ipa, w.phonetic_ipa)} ${ipaBtn(speakTarget(w.ipa, w.phonetic_ipa), false, "Listen")}`;

  let html = `
    <p style="margin-top:0;color:var(--muted);">${esc(w.def)}</p>
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
      <span class="badge">${esc(w.pos)}</span>
      <span class="badge">${esc(w.domain)}</span>
      <span class="origin-pill origin-${esc(w.origin)}">${esc(w.origin)}: ${esc(w.relation)}</span>
      ${w.gender ? `<span class="badge">Gender/Class: ${esc(w.gender)}</span>` : ""}
      ${w.consonant_root ? `<span class="badge badge-accent">Root √${esc(w.consonant_root)}</span>` : ""}
    </div>
    <table style="margin-bottom:12px;">
      <tr><td><strong>Morpheme Breakdown</strong></td><td><span class="seg-txt">${esc(w.segmented)}</span></td></tr>
      <tr><td><strong>Leipzig Gloss</strong></td><td><span class="gloss-txt">${esc(w.morpheme_gloss)}</span></td></tr>
      <tr><td><strong>Semantic Subtree Root</strong></td><td><strong>${esc(w.root_id)}</strong> (depth ${w.depth})</td></tr>
    </table>
  `;

  if (w.inflections?.length) {
    html += `<h3>Inflected Forms</h3><table style="margin-bottom:12px;"><thead><tr><th>Category</th><th>Form 1</th><th>Form 2</th><th>IPA</th></tr></thead><tbody>` +
      w.inflections.map((inf) => `<tr><td><strong>${esc(inf.label)}</strong></td><td><span class="word-em">${esc(inf.sg)}</span></td><td>${esc(inf.pl)}</td><td>${formatIpaPair(inf.ipa, inf.phonetic_ipa)} ${ipaBtn(speakTarget(inf.ipa, inf.phonetic_ipa))}</td></tr>`).join("") +
      `</tbody></table>`;
  }

  const famSize = w.family?.nodes?.length || 1;
  html += `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-top:12px;">
      <span style="font-size:12.5px;color:var(--muted);">Semantic Family: <strong>${famSize}</strong> connected word(s)</span>
      <button class="btn btn-primary btn-sm" id="wmOpenTreeBtn">🌿 View Family Subtree</button>
    </div>
  `;
  $("wmBody").innerHTML = html;
  $("wmOpenTreeBtn").addEventListener("click", () => {
    $("wordModal").classList.remove("open");
    switchMainTab("trees");
    loadFamilyTree(w.root_id);
  });
  $("wordModal").classList.add("open");
}

// ---------------------------------------------------------------------------
// Interactive SVG Semantic Subtree Visualizer & Analytics
// ---------------------------------------------------------------------------

function renderAnalyticsAndFamilyChips(d) {
  const a = d.lexicon_analytics;

  // Family chips
  const chips = $("familyChips");
  chips.innerHTML = (a.showcase_families || []).map((f) =>
    `<button class="chip" data-rid="${esc(f.root_id)}"><strong>${esc(f.root_ortho)}</strong> · ${esc(f.root_gloss)} (${f.size})</button>`
  ).join("");
  chips.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      chips.querySelectorAll(".chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadFamilyTree(btn.dataset.rid);
    });
  });

  // Zipf curve bars
  const maxC = Math.max(...(a.zipf_length_curve || []).map((b) => b.mean_chars), 1);
  $("zipfBars").innerHTML = (a.zipf_length_curve || []).map((b) => `
    <div class="bar-row">
      <span>Rank ${esc(b.bucket)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.round((b.mean_chars / maxC) * 100)}%"></div></div>
      <span class="ipa">${b.mean_chars} ch (${b.mean_syllables} syl)</span>
    </div>
  `).join("");

  // Origin breakdown
  const tot = a.total_words || 1;
  $("originBars").innerHTML = Object.entries(a.origin_counts || {}).map(([k, v]) => `
    <div class="bar-row">
      <span class="origin-pill origin-${esc(k)}">${esc(k)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, Math.round((v / tot) * 100))}%"></div></div>
      <span style="font-size:12px;color:var(--muted);">${v.toLocaleString()} (${((100 * v) / tot).toFixed(1)}%)</span>
    </div>
  `).join("");

  // Top phonemes
  const maxP = Math.max(...(a.top_phonemes || []).map((x) => x.pct), 1);
  $("phonemeBars").innerHTML = (a.top_phonemes || []).slice(0, 12).map((x) => `
    <div class="bar-row">
      <span><span class="ipa">/${esc(x.ipa)}/</span> ⟨${esc(x.ortho)}⟩</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.round((x.pct / maxP) * 100)}%"></div></div>
      <span style="font-size:12px;color:var(--muted);">${x.pct}%</span>
    </div>
  `).join("");
}

async function loadFamilyTree(conceptId) {
  if (!state.langId || !conceptId) return;
  const res = await fetch(`/api/lang/${state.langId}/family/${encodeURIComponent(conceptId.trim().toLowerCase())}`);
  if (!res.ok) {
    $("treeCanvas").innerHTML = `<div style="padding:24px;color:var(--muted);">Concept “${esc(conceptId)}” not found in this lexicon.</div>`;
    return;
  }
  const fg = await res.json();
  renderSvgFamilyTree(fg);
}

function renderSvgFamilyTree(fg) {
  const nodes = fg.nodes || [];
  const edges = fg.edges || [];
  if (!nodes.length) return;

  // Group nodes into depth columns (column 0 = root, 1 = depth 1, 2 = depth 2, etc.)
  const byDepth = new Map();
  for (const n of nodes) {
    const col = n.external_compound_part ? 0 : (n.depth || 0);
    if (!byDepth.has(col)) byDepth.set(col, []);
    byDepth.get(col).push(n);
  }
  const cols = [...byDepth.keys()].sort((a, b) => a - b);
  const colW = 285;
  const rowH = 74;
  const maxRows = Math.max(...cols.map((c) => byDepth.get(c).length), 1);
  const width = Math.max(760, cols.length * colW + 80);
  const height = Math.max(360, maxRows * rowH + 60);

  const pos = new Map();
  cols.forEach((col, ci) => {
    const arr = byDepth.get(col);
    const totalH = arr.length * rowH;
    const startY = (height - totalH) / 2 + rowH / 2;
    arr.forEach((n, ri) => {
      pos.set(n.id, { x: 40 + ci * colW, y: startY + ri * rowH });
    });
  });

  const colorMap = {
    root: "#e0b05c",
    derived: "#57c4ad",
    compound: "#6cb4ee",
    analytic_compound: "#6cb4ee",
    colexified: "#9e8cf2",
    converted: "#9e8cf2",
    templatic: "#e57a8a",
    reduplicated: "#d5ddee",
  };

  let svg = `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;

  // Draw edges
  for (const e of edges) {
    const p1 = pos.get(e.source);
    const p2 = pos.get(e.target);
    if (!p1 || !p2) continue;
    const x1 = p1.x + 195;
    const y1 = p1.y;
    const x2 = p2.x;
    const y2 = p2.y;
    const mx = (x1 + x2) / 2;
    const stroke = colorMap[e.origin] || "#5c6c8a";
    svg += `<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-opacity="0.65" stroke-width="1.8" />`;
    svg += `<text x="${mx}" y="${(y1 + y2) / 2 - 4}" text-anchor="middle" fill="${stroke}" font-size="10.5" font-family="monospace">${esc(e.relation)}</text>`;
  }

  // Draw nodes
  for (const n of nodes) {
    const p = pos.get(n.id);
    if (!p) continue;
    const col = n.external_compound_part ? "#6cb4ee" : (colorMap[n.origin] || "#e0b05c");
    const rx = p.x;
    const ry = p.y - 26;
    svg += `
      <g class="tree-node" data-wid="${esc(n.id)}" style="cursor:pointer;">
        <rect x="${rx}" y="${ry}" width="195" height="52" rx="8" fill="#171c26" stroke="${col}" stroke-width="${n.id === fg.root_id ? 2.4 : 1.3}" />
        <text x="${rx + 10}" y="${ry + 20}" fill="#ffffff" font-size="14" font-weight="700" font-family="Georgia, serif">${esc(n.ortho)}</text>
        <text x="${rx + 185}" y="${ry + 19}" text-anchor="end" fill="${col}" font-size="10" font-family="monospace">${esc(n.pos)}</text>
        <text x="${rx + 10}" y="${ry + 36}" fill="#b7c3dc" font-size="11.5" font-family="system-ui">${esc(n.gloss)} ${n.segmented && n.segmented !== n.ortho ? `(${esc(n.segmented)})` : ""}</text>
      </g>
    `;
  }
  svg += `</svg>`;
  $("treeCanvas").innerHTML = svg;
  $("treeCanvas").querySelectorAll(".tree-node").forEach((g) => {
    g.addEventListener("click", () => openWordModal(g.dataset.wid));
  });
}

// ---------------------------------------------------------------------------
// Saved Library
// ---------------------------------------------------------------------------

async function refreshSavedLibrary() {
  const res = await fetch("/api/saved");
  const data = await res.json();
  const list = data.saved || [];
  state.savedLanguages = list;
  if (typeof refreshCompareSelectors === "function") refreshCompareSelectors();
  $("savedCountBadge").textContent = `${list.length} saved`;
  if (!list.length) {
    $("savedGrid").innerHTML = `<p style="color:var(--muted);">No saved languages yet. Click <strong>💾 Save Language</strong> in the top bar to save any generated language pack!</p>`;
    return;
  }
  $("savedGrid").innerHTML = list.map((item) => `
    <div class="saved-card">
      <div>
        <span class="word-em" style="font-size:18px;">${esc(item.name)}</span>
        <span class="ipa" style="margin-left:6px;">${esc(item.endonym_ipa)}</span>
      </div>
      <div style="font-size:11.5px;color:var(--muted);">seed: <code>${esc(item.seed)}</code> · ${item.total_words.toLocaleString()} words</div>
      <div style="display:flex;flex-wrap:wrap;gap:4px;">
        ${(item.badges || []).slice(0, 5).map((b) => `<span class="badge">${esc(b)}</span>`).join("")}
      </div>
      <div style="display:flex;gap:8px;margin-top:6px;">
        <button class="btn btn-primary btn-sm" data-load="${esc(item.slug)}">Load</button>
        <button class="btn btn-danger btn-sm" data-del="${esc(item.slug)}">Delete</button>
      </div>
    </div>
  `).join("");

  $("savedGrid").querySelectorAll("[data-load]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const slug = btn.dataset.load;
      const r = await fetch(`/api/saved/${encodeURIComponent(slug)}/load`, { method: "POST" });
      const d = await r.json();
      if (!r.ok) { toast("Failed to load saved language"); return; }
      state.summary = d;
      state.langId = d.lang_id;
      populateFormFromResolvedConfig(d.config);
      $("yamlEditor").value = d.config_yaml || "";
      renderLanguage(d);
      loadDictionary(1);
      switchMainTab("summary");
      toast(`Loaded saved language ${d.name}`);
    });
  });

  $("savedGrid").querySelectorAll("[data-del]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const slug = btn.dataset.del;
      await fetch(`/api/saved/${encodeURIComponent(slug)}`, { method: "DELETE" });
      refreshSavedLibrary();
      toast(`Deleted ${slug}`);
    });
  });
}

// ---------------------------------------------------------------------------
// Navigation & Event Wiring
// ---------------------------------------------------------------------------

function switchMainTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "compare") {
    refreshCompareSelectors();
    if (!state.compareData) runComparison();
  }
}

async function init() {
  // Load presets
  const presRes = await fetch("/api/presets");
  const presData = await presRes.json();
  state.presets = presData.presets || {};
  const pSel = $("cfg_preset");
  pSel.innerHTML = Object.entries(state.presets)
    .map(([k, v]) => `<option value="${esc(k)}">${esc(v.label)}</option>`)
    .join("");
  pSel.value = "melodic_elvish";

  // Changing preset resets explicit overrides to auto so the preset takes effect cleanly!
  pSel.addEventListener("change", () => {
    resetFormToAuto(true);
    generateFromPayload({ config: readConfigFromForm() }, false);
  });

  // Main Tabs
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchMainTab(btn.dataset.tab));
  });

  // Sidebar HTML Form vs YAML toggle
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b === btn));
      const isForm = btn.dataset.side === "form";
      $("sideFormPane").style.display = isForm ? "block" : "none";
      $("formFooter").style.display = isForm ? "flex" : "none";
      $("sideYamlPane").style.display = isForm ? "none" : "block";
    });
  });

  // Action Buttons
  $("btnGenerate").addEventListener("click", () => {
    generateFromPayload({ config: readConfigFromForm() }, false);
  });

  $("btnGenYaml").addEventListener("click", () => {
    generateFromPayload({ yaml_text: $("yamlEditor").value }, true);
  });

  $("btnCopyYaml").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("yamlEditor").value);
    toast("Copied concise YAML config!");
  });

  $("btnResetAuto").addEventListener("click", () => {
    resetFormToAuto(false);
    generateFromPayload({ config: readConfigFromForm() }, false);
  });

  $("btnRandomSeed").addEventListener("click", () => {
    $("cfg_seed").value = String(Math.floor(Math.random() * 999999) + 1);
    generateFromPayload({ config: readConfigFromForm() }, false);
  });

  $("btnRandomConfig").addEventListener("click", () => {
    resetFormToAuto(false);
    $("cfg_seed").value = String(Math.floor(Math.random() * 999999) + 1);
    generateFromPayload({ config: readConfigFromForm() }, true);
  });

  $("btnSaveLang").addEventListener("click", async () => {
    if (!state.langId) return;
    const res = await fetch(`/api/lang/${state.langId}/save`, { method: "POST" });
    const d = await res.json();
    if (res.ok) {
      refreshSavedLibrary();
      toast(`Saved ${d.name} to saved_languages/${d.slug}/`);
    }
  });

  // Dictionary search & filters
  const triggerDict = () => {
    clearTimeout(state.dictTimer);
    state.dictTimer = setTimeout(() => loadDictionary(1), 160);
  };
  $("dictSearch").addEventListener("input", triggerDict);
  $("dictPos").addEventListener("change", () => loadDictionary(1));
  $("dictOrigin").addEventListener("change", () => loadDictionary(1));
  $("dictDomain").addEventListener("change", () => loadDictionary(1));
  $("btnDictPrev").addEventListener("click", () => loadDictionary(Math.max(1, state.dictPage - 1)));
  $("btnDictNext").addEventListener("click", () => loadDictionary(state.dictPage + 1));

  // Tree search
  $("btnTreeSearch").addEventListener("click", () => loadFamilyTree($("treeSearchInput").value));
  $("treeSearchInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadFamilyTree($("treeSearchInput").value);
  });

  // Live English -> Conlang Passage Translator
  $("btnTranslatePassage").addEventListener("click", () => translateCurrentPassage());

  // Live Sentence Composer
  $("btnCompose").addEventListener("click", async () => {
    if (!state.langId) return;
    const payload = {
      clause_type: $("cmp_clause_type")?.value || "standard",
      verb: $("cmp_verb").value,
      subject_type: $("cmp_subj_type").value,
      subject_value: $("cmp_subj_val").value,
      subject_adj: $("cmp_subj_adj").value,
      subject_num: $("cmp_subj_num").value,
      subject_def: true,
      object_value: $("cmp_obj_val").value,
      object_adj: $("cmp_obj_adj").value,
      object_num: "SG",
      object_def: true,
      recipient_value: $("cmp_recip_val")?.value || "",
      oblique_adp: $("cmp_obl_adp").value,
      oblique_noun: $("cmp_obl_noun").value,
      tense: $("cmp_tense").value,
      aspect: $("cmp_aspect").value,
      mood: $("cmp_mood").value,
      evidential: $("cmp_evid").value,
      voice: $("cmp_voice").value,
      modal: $("cmp_modal")?.value || "",
      negated: $("cmp_neg").checked,
      question: $("cmp_q").checked,
    };
    const res = await fetch(`/api/lang/${state.langId}/compose`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const ex = await res.json();
    $("composerResult").innerHTML = renderExampleCard(ex);
  });

  // Modal close
  $("btnCloseModal").addEventListener("click", () => $("wordModal").classList.remove("open"));
  $("wordModal").addEventListener("click", (e) => {
    if (e.target === $("wordModal")) $("wordModal").classList.remove("open");
  });

  // Wire Family Tree & Side-by-Side Comparison controls
  wireFamilyControls();
  wireCompareControls();

  // Initial generation + saved lists + sound laws + sample passages
  await Promise.all([
    generateFromPayload({ config: readConfigFromForm() }, false),
    refreshSavedLibrary(),
    loadSoundLawsCatalog(),
    refreshSavedFamilies(),
    loadSamplePassages(),
  ]);
  await translateCurrentPassage();
  // If a pre-built showcase family exists, preload it; otherwise initialize from active language
  const famSel = $("savedFamilySelect");
  if (famSel.options.length > 1) {
    await loadSavedFamilyBySlug(famSel.options[1].value, false);
  } else if (state.langId) {
    await createNewFamilyFromActive(false);
  }
}

// ---------------------------------------------------------------------------
// Layer 6: Interactive Phylogenetic Language Family Tree
// ---------------------------------------------------------------------------

async function loadSoundLawsCatalog() {
  const res = await fetch("/api/sound-changes");
  if (!res.ok) return;
  const data = await res.json();
  state.soundLaws = data.rules || [];
  $("evoSoundLawList").innerHTML = state.soundLaws.map((r) => `
    <label class="law-row" title="${esc(r.description)} (${esc(r.citation)})">
      <input type="checkbox" class="evo-law-chk" value="${esc(r.id)}" />
      <span><strong>${esc(r.name)}</strong> <code>${esc(r.notation)}</code></span>
    </label>
  `).join("");
}

async function createNewFamilyFromActive(showToast = true) {
  if (!state.langId) return;
  const res = await fetch("/api/family/create", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lang_id: state.langId }),
  });
  const fam = await res.json().catch(() => ({}));
  if (!res.ok) {
    toast(`Error creating family (${res.status}): ${fam.detail || "restart server to load latest endpoints"}`);
    return;
  }
  state.family = fam;
  state.selectedNodeId = fam.root_node_id;
  renderFamilyTreeWorkspace();
  if (showToast) toast(`Started ${fam.family_name} family from Proto-${fam.nodes[0].name}`);
}

async function evolveDaughterFromSelected() {
  if (!state.family) {
    await createNewFamilyFromActive(false);
  }
  if (!state.family) return;
  const checkedLaws = [...document.querySelectorAll(".evo-law-chk:checked")].map((el) => el.value);
  const seedRaw = $("evo_seed").value.trim() || String(Math.floor(Math.random() * 99999));
  const seedVal = /^-?\d+$/.test(seedRaw) ? Number(seedRaw) : seedRaw;
  const gramVal = parseBoolOrAuto($("evo_grammaticalization").value);

  const evoCfg = {
    name: $("evo_name").value.trim() || "auto",
    seed: seedVal,
    centuries: Math.max(1, Math.min(30, Number($("evo_centuries").value) || 6)),
    evolution_profile: $("evo_profile").value,
    branch_label: $("evo_branch_label").value.trim(),
    sound_changes: checkedLaws.length ? checkedLaws : "auto",
    enable_tonogenesis: parseBoolOrAuto($("evo_tonogenesis").value),
    enable_grammaticalization: gramVal,
    enable_morphosyntactic_drift: gramVal,
  };

  $("btnSpawnDaughter").disabled = true;
  $("btnSpawnDaughter").textContent = "⏳ Evolving 10,000 words…";
  try {
    const res = await fetch(`/api/family/${encodeURIComponent(state.family.family_id)}/evolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parent_node_id: state.selectedNodeId, evolution_config: evoCfg }),
    });
    const fam = await res.json();
    if (!res.ok) {
      toast("Evolution error: " + (fam.detail || "failed"));
      return;
    }
    state.family = fam;
    state.selectedNodeId = fam.new_node_id || state.selectedNodeId;
    // Bump branch seed for effortless repeated branching!
    $("evo_seed").value = String(Math.floor(Math.random() * 90000) + 100);
    $("evo_name").value = "auto";
    $("evo_branch_label").value = "";
    renderFamilyTreeWorkspace();
    const nd = fam.nodes.find((n) => n.node_id === state.selectedNodeId);
    toast(`Evolved ${nd?.name || "daughter"} (+${evoCfg.centuries * 100} yrs)`);
  } finally {
    $("btnSpawnDaughter").disabled = false;
    $("btnSpawnDaughter").textContent = "🌿 Evolve & Add Daughter to Tree";
  }
}

async function quickSplit3Daughters() {
  if (!state.family) return;
  $("btnQuickBranch3").disabled = true;
  $("btnQuickBranch3").textContent = "⏳ Evolving 3 branches…";
  try {
    const cent = Math.max(2, Math.min(20, Number($("evo_centuries").value) || 6));
    const res = await fetch(`/api/family/${encodeURIComponent(state.family.family_id)}/quick-branch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parent_node_id: state.selectedNodeId, centuries: cent }),
    });
    const fam = await res.json();
    if (!res.ok) { toast("Error branching family"); return; }
    state.family = fam;
    if (fam.new_node_ids?.length) state.selectedNodeId = fam.new_node_ids[0];
    renderFamilyTreeWorkspace();
    toast(`Evolved 3 divergent branches from ${state.family.nodes.find((n) => n.node_id === state.selectedNodeId)?.name || "branch"}!`);
  } finally {
    $("btnQuickBranch3").disabled = false;
    $("btnQuickBranch3").textContent = "⚡ Quick-Split 3 Divergent Daughters";
  }
}

async function openSelectedNodeInWorkbench() {
  if (!state.family || !state.selectedNodeId) return;
  const res = await fetch(
    `/api/family/${encodeURIComponent(state.family.family_id)}/node/${encodeURIComponent(state.selectedNodeId)}/open`,
    { method: "POST" }
  );
  const d = await res.json();
  if (!res.ok) { toast("Failed to open language"); return; }
  state.summary = d;
  state.langId = d.lang_id;
  populateFormFromResolvedConfig(d.config);
  $("yamlEditor").value = d.config_yaml || "";
  renderLanguage(d);
  loadDictionary(1);
  switchMainTab("summary");
  toast(`Opened ${d.name} (${d.lexicon_analytics.total_words.toLocaleString()} words) in full workbench!`);
}

async function pruneSelectedNode() {
  if (!state.family || !state.selectedNodeId || state.selectedNodeId === state.family.root_node_id) return;
  const res = await fetch(
    `/api/family/${encodeURIComponent(state.family.family_id)}/node/${encodeURIComponent(state.selectedNodeId)}`,
    { method: "DELETE" }
  );
  if (!res.ok) return;
  state.family = await res.json();
  state.selectedNodeId = state.family.root_node_id;
  renderFamilyTreeWorkspace();
  toast("Pruned branch from family tree.");
}

async function saveActiveFamily() {
  if (!state.family) return;
  const res = await fetch(`/api/family/${encodeURIComponent(state.family.family_id)}/save`, { method: "POST" });
  const d = await res.json();
  if (res.ok) {
    refreshSavedFamilies();
    toast(`Saved ${state.family.family_name} family (${state.family.num_languages} languages) to saved_families/${d.slug}/`);
  }
}

async function refreshSavedFamilies() {
  const res = await fetch("/api/families/saved");
  if (!res.ok) return;
  const data = await res.json();
  const list = data.saved || [];

  // Populate dropdown in Family Tree tab
  const sel = $("savedFamilySelect");
  sel.innerHTML = `<option value="">Load a saved language family (${list.length})…</option>` +
    list.map((f) => `<option value="${esc(f.slug)}">${esc(f.family_name)} (${f.num_languages} langs: ${esc((f.languages || []).join(", "))})</option>`).join("");

  // Populate Saved Library cards
  $("savedFamCountBadge").textContent = `${list.length} saved`;
  if (!list.length) {
    $("savedFamiliesGrid").innerHTML = `<p style="color:var(--muted);">No saved language families yet. Create a tree in the <strong>🌳 Family Tree</strong> tab and click Save Family!</p>`;
    return;
  }
  $("savedFamiliesGrid").innerHTML = list.map((f) => `
    <div class="saved-card">
      <div><span class="word-em" style="font-size:18px;">${esc(f.family_name)} Family</span></div>
      <div style="font-size:12px;color:var(--muted);">Proto-${esc(f.proto_name)} · ${f.num_languages} languages</div>
      <div style="display:flex;flex-wrap:wrap;gap:4px;">
        ${(f.languages || []).map((ln) => `<span class="badge">${esc(ln)}</span>`).join("")}
      </div>
      <div style="display:flex;gap:8px;margin-top:6px;">
        <button class="btn btn-primary btn-sm" data-load-fam="${esc(f.slug)}">Open Tree</button>
        <button class="btn btn-danger btn-sm" data-del-fam="${esc(f.slug)}">Delete</button>
      </div>
    </div>
  `).join("");

  $("savedFamiliesGrid").querySelectorAll("[data-load-fam]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await loadSavedFamilyBySlug(btn.dataset.loadFam, true);
      switchMainTab("family");
    });
  });
  $("savedFamiliesGrid").querySelectorAll("[data-del-fam]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await fetch(`/api/families/saved/${encodeURIComponent(btn.dataset.delFam)}`, { method: "DELETE" });
      refreshSavedFamilies();
      toast(`Deleted saved family ${btn.dataset.delFam}`);
    });
  });
}

async function loadSavedFamilyBySlug(slug, showToast = true) {
  if (!slug) return;
  const res = await fetch(`/api/families/saved/${encodeURIComponent(slug)}/load`, { method: "POST" });
  if (!res.ok) { toast("Failed to load family"); return; }
  const fam = await res.json();
  state.family = fam;
  state.selectedNodeId = fam.root_node_id;
  renderFamilyTreeWorkspace();
  if (showToast) toast(`Loaded ${fam.family_name} family (${fam.num_languages} languages)`);
}

function renderFamilyTreeWorkspace() {
  const fam = state.family;
  if (!fam) return;

  $("famNameBadge").textContent = `${fam.family_name} (${fam.num_languages} language${fam.num_languages === 1 ? "" : "s"})`;
  $("btnSaveFamily").disabled = false;
  const expBase = `/api/family/${encodeURIComponent(fam.family_id)}/export`;
  $("btnExportChronicle").href = `${expBase}/chronicle`;
  $("btnExportChronicle").style.display = "inline-flex";
  $("btnExportCognates").href = `${expBase}/cognates`;
  $("btnExportCognates").style.display = "inline-flex";

  $("familyWorkArea").style.display = "grid";
  $("familyCompareArea").style.display = "block";

  renderPhylogeneticSvg(fam);
  renderSelectedNodeInspector(fam);
  renderParallelSentences(fam.parallel_sentences);
  renderCognateTable(fam.cognate_table);
  renderSimilarityMatrix(fam.similarity_matrix);
  if (typeof refreshCompareSelectors === "function") refreshCompareSelectors();
}

function renderPhylogeneticSvg(fam) {
  const nodes = fam.nodes || [];
  const edges = fam.edges || [];
  if (!nodes.length) return;

  const byId = new Map(nodes.map((n) => [n.node_id, n]));

  // Compute generation depth & leaf counts (Reingold-Tilford clean non-overlapping layout!)
  const depthMap = new Map();
  const leafCount = new Map();

  function measure(nid, depth) {
    depthMap.set(nid, depth);
    const nd = byId.get(nid);
    const chs = (nd?.children || []).filter((c) => byId.has(c));
    if (!chs.length) {
      leafCount.set(nid, 1);
      return 1;
    }
    let sum = 0;
    for (const c of chs) sum += measure(c, depth + 1);
    leafCount.set(nid, sum);
    return sum;
  }
  const totalLeaves = measure(fam.root_node_id, 0);
  const maxDepth = Math.max(...depthMap.values(), 0);

  const boxW = 225;
  const boxH = 82;
  const colGap = 115;
  const rowGap = 104;
  const padX = 36;
  const padY = 44;

  const width = Math.max(820, padX * 2 + (maxDepth + 1) * boxW + maxDepth * colGap + 40);
  const height = Math.max(320, padY * 2 + totalLeaves * rowGap);

  const pos = new Map();
  function assignCoords(nid, topLeaf) {
    const nd = byId.get(nid);
    const leaves = leafCount.get(nid) || 1;
    const d = depthMap.get(nid) || 0;
    const x = padX + d * (boxW + colGap);
    const y = padY + (topLeaf + leaves / 2) * rowGap;
    pos.set(nid, { x, y });
    let cursor = topLeaf;
    for (const c of (nd?.children || [])) {
      if (!byId.has(c)) continue;
      assignCoords(c, cursor);
      cursor += leafCount.get(c) || 1;
    }
  }
  assignCoords(fam.root_node_id, 0);

  const profileColor = {
    proto: "#e0b05c",
    leniting_romance: "#57c4ad",
    chain_shift_germanic: "#6cb4ee",
    tonogenetic_asian: "#e57a8a",
    harmonic_steppe: "#9e8cf2",
    conservative_archaic: "#d2b48c",
    innovative_analytic: "#f29f67",
  };

  let svg = `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;

  // Subtle generation guide columns
  for (let d = 0; d <= maxDepth; d++) {
    const gx = padX + d * (boxW + colGap) + boxW / 2;
    svg += `<line x1="${gx}" y1="24" x2="${gx}" y2="${height - 12}" stroke="#1e2636" stroke-dasharray="4 4" />`;
    svg += `<text x="${gx}" y="18" text-anchor="middle" fill="#6f7d99" font-size="11" font-family="monospace">${d === 0 ? "PROTO (YR 0)" : `GEN ${d}`}</text>`;
  }

  // Curved phylogenetic edges
  for (const e of edges) {
    const p1 = pos.get(e.source);
    const p2 = pos.get(e.target);
    if (!p1 || !p2) continue;
    const x1 = p1.x + boxW;
    const y1 = p1.y;
    const x2 = p2.x;
    const y2 = p2.y;
    const mx = (x1 + x2) / 2;
    const col = profileColor[e.profile] || "#57c4ad";
    svg += `<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" fill="none" stroke="${col}" stroke-opacity="0.72" stroke-width="2.2" />`;
    svg += `<text x="${mx}" y="${(y1 + y2) / 2 - 5}" text-anchor="middle" fill="${col}" font-size="10.5" font-family="monospace">+${e.centuries * 100} yrs</text>`;
    svg += `<text x="${mx}" y="${(y1 + y2) / 2 + 10}" text-anchor="middle" fill="#8996b2" font-size="9.5" font-family="system-ui">${esc((e.sound_changes || []).slice(0, 2).join(", "))}</text>`;
  }

  // Language Nodes
  for (const nd of nodes) {
    const p = pos.get(nd.node_id);
    if (!p) continue;
    const isSel = nd.node_id === state.selectedNodeId;
    const col = profileColor[nd.evolution_profile] || "#e0b05c";
    const rx = p.x;
    const ry = p.y - boxH / 2;
    const g = nd.grammar_summary || {};
    const ph = nd.phonology_summary || {};
    const subline = `${g.word_order} · ${g.cases}c · ${ph.consonants}C/${ph.vowels}V${ph.tone && ph.tone !== "none" ? ` · ${ph.tone}` : ""}`;
    svg += `
      <g class="fam-node" data-nid="${esc(nd.node_id)}" style="cursor:pointer;">
        ${isSel ? `<rect x="${rx - 4}" y="${ry - 4}" width="${boxW + 8}" height="${boxH + 8}" rx="12" fill="none" stroke="#e0b05c" stroke-width="2.2" stroke-opacity="0.85" />` : ""}
        <rect x="${rx}" y="${ry}" width="${boxW}" height="${boxH}" rx="9" fill="${isSel ? "#202838" : "#151a24"}" stroke="${col}" stroke-width="${isSel ? 2.4 : 1.5}" />
        <text x="${rx + 12}" y="${ry + 22}" fill="#ffffff" font-size="15" font-weight="700" font-family="Georgia, serif">${esc(nd.name)}</text>
        <text x="${rx + boxW - 10}" y="${ry + 20}" text-anchor="end" fill="${col}" font-size="10.5" font-family="monospace">Yr ${nd.total_centuries * 100}</text>
        <text x="${rx + 12}" y="${ry + 39}" fill="#57c4ad" font-size="11" font-family="monospace">${esc(nd.endonym_ipa)}</text>
        <text x="${rx + 12}" y="${ry + 56}" fill="#c9d3e6" font-size="11" font-family="system-ui">${esc(subline)}</text>
        <text x="${rx + 12}" y="${ry + 72}" fill="#8b97b0" font-size="10" font-family="system-ui">${esc(nd.branch_label)}${nd.parent_id ? ` · ${nd.swadesh_retention_pct}% cog` : ""}</text>
      </g>
    `;
  }

  svg += `</svg>`;
  $("familyTreeCanvas").innerHTML = svg;
  $("familyTreeCanvas").querySelectorAll(".fam-node").forEach((g) => {
    g.addEventListener("click", () => {
      state.selectedNodeId = g.dataset.nid;
      renderPhylogeneticSvg(state.family);
      renderSelectedNodeInspector(state.family);
    });
  });
}

function renderSelectedNodeInspector(fam) {
  const nd = fam.nodes.find((n) => n.node_id === state.selectedNodeId) || fam.nodes[0];
  if (!nd) return;

  $("selNodeTitle").innerHTML = `${esc(nd.name)} <span class="ipa">${esc(nd.endonym_ipa)}</span> ${ipaBtn(nd.endonym_ipa)}`;
  $("selNodeYear").textContent = nd.parent_id ? `Year +${nd.total_centuries * 100} (${nd.branch_label})` : "Year 0 (Proto-Language)";
  $("evoParentLabel").textContent = `${nd.name} (Yr ${nd.total_centuries * 100})`;
  $("selNodeBadges").innerHTML = (nd.badges || []).map((b) => `<span class="badge">${esc(b)}</span>`).join("");
  $("btnPruneNode").style.display = nd.parent_id ? "inline-flex" : "none";

  const ch = nd.chronicle;
  if (!ch) {
    $("selNodeChronicle").innerHTML = `
      <p style="color:var(--muted);font-size:12.5px;margin:0;">
        <strong>Proto-${esc(nd.name)}</strong> is the ancestral root of the <strong>${esc(fam.family_name)}</strong> language family (10,000 reconstructed words).
        Use the panel on the right to evolve individual daughter branches with specific historical sound laws, or click <strong>⚡ Quick-Split 3 Divergent Daughters</strong> to watch a multi-branch family diverge immediately!
      </p>
    `;
    return;
  }

  let html = `
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;font-size:12px;">
      <span class="badge badge-accent">From ${esc(ch.parent_name)} (+${ch.centuries * 100} yrs)</span>
      <span class="badge badge-teal">Swadesh Cognates: ${ch.swadesh_cognate_retention_pct}%</span>
      <span class="badge">Overall Retention: ${ch.overall_cognate_retention_pct}%</span>
      ${ch.phonemes_gained?.length ? `<span class="badge">Gained: <span class="ipa">${esc(ch.phonemes_gained.join(" "))}</span></span>` : ""}
      ${ch.phonemes_lost?.length ? `<span class="badge">Lost: <span class="ipa">${esc(ch.phonemes_lost.join(" "))}</span></span>` : ""}
    </div>
    <h3 style="margin:6px 0;">Ordered Sound Laws (${ch.sound_changes?.length || 0})</h3>
    <table>
      <thead><tr><th>#</th><th>Sound Law</th><th>IPA Rule</th><th>Words Hit</th></tr></thead>
      <tbody>
        ${(ch.sound_changes || []).map((r, i) => `
          <tr>
            <td>${i + 1}</td>
            <td><strong>${esc(r.name)}</strong><br/><span style="font-size:11px;color:var(--muted);">${esc(r.citation)}</span></td>
            <td><span class="ipa">${esc(r.notation)}</span></td>
            <td>${r.words_affected.toLocaleString()}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;

  if (ch.grammar_changes?.length) {
    html += `<h3 style="margin:10px 0 4px;">Grammaticalization &amp; Morphosyntactic Drift</h3><ul class="diag-list">${ch.grammar_changes.map((g) => `<li>${esc(g)}</li>`).join("")}</ul>`;
  }
  if (ch.semantic_shifts?.length) {
    html += `<h3 style="margin:10px 0 4px;">Notable CLICS³ Semantic Shifts</h3><ul class="diag-list">` +
      ch.semantic_shifts.slice(0, 5).map((s) => `<li><strong>${esc(s.concept)}</strong>: shifted from <em>${esc(s.shifted_from)}</em> (*${esc(s.parent_donor_word)} → <strong>${esc(s.new_word)}</strong>; replaced *${esc(s.old_parent_word)})</li>`).join("") +
      `</ul>`;
  }
  $("selNodeChronicle").innerHTML = html;
}

function renderParallelSentences(par) {
  if (!par?.comparisons?.length) {
    $("parallelSentencesWrap").innerHTML = "";
    return;
  }
  $("parallelSentencesWrap").innerHTML = par.comparisons.slice(0, 5).map((c) => `
    <div class="example-card">
      <div class="example-cat">${esc(c.category)} — “${esc(c.english)}”</div>
      <table style="margin-top:6px;">
        <tbody>
          ${c.versions.map((v) => `
            <tr>
              <td style="width:140px;"><strong>${esc(v.name)}</strong> <span style="font-size:11px;color:var(--muted);">Yr ${v.year}</span></td>
              <td><span class="word-em" style="font-size:15px;">${esc(v.ortho)}</span><br/><span class="ipa">${esc(v.ipa)}</span></td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `).join("");
}

function renderCognateTable(ct) {
  if (!ct?.columns?.length) return;
  const cols = ct.columns;
  let html = `<table><thead><tr><th>English</th><th>POS</th>${cols.map((c) => `<th>${esc(c.name)}<br/><span style="font-size:10px;font-weight:400;">Yr ${c.year}</span></th>`).join("")}</tr></thead><tbody>`;
  for (const r of ct.rows) {
    html += `<tr><td><strong>${esc(r.gloss)}</strong></td><td><code>${esc(r.pos)}</code></td>`;
    for (const c of cols) {
      const cell = r.cells[c.node_id];
      if (!cell) { html += `<td>—</td>`; continue; }
      html += `<td title="${esc(cell.relation)} (${esc(cell.status)})"><span class="cog-${esc(cell.status)}">${esc(cell.ortho)}</span> ${ipaBtn(cell.ipa)}<br/><span class="ipa" style="font-size:10.5px;">${esc(cell.ipa)}</span></td>`;
    }
    html += `</tr>`;
  }
  html += `</tbody></table>`;
  $("cognateTableWrap").innerHTML = html;
}

function renderSimilarityMatrix(sim) {
  if (!sim?.labels?.length) return;
  const labels = sim.labels;
  let html = `<table><thead><tr><th>Language</th>${labels.map((l) => `<th style="text-align:center;">${esc(l.name)}</th>`).join("")}</tr></thead><tbody>`;
  for (const row of sim.matrix) {
    html += `<tr><td><strong>${esc(row.name)}</strong></td>`;
    for (const val of row.values) {
      const alpha = Math.max(0.08, Math.min(0.42, (val / 100) * 0.42));
      html += `<td class="sim-cell" style="background:rgba(87,196,173,${alpha.toFixed(2)});">${val}%</td>`;
    }
    html += `</tr>`;
  }
  html += `</tbody></table>`;
  $("similarityMatrixWrap").innerHTML = html;
}

function wireFamilyControls() {
  $("btnStartFamily").addEventListener("click", () => createNewFamilyFromActive(true));
  $("btnSpawnDaughter").addEventListener("click", () => evolveDaughterFromSelected());
  $("btnQuickBranch3").addEventListener("click", () => quickSplit3Daughters());
  $("btnOpenNodeWorkbench").addEventListener("click", () => openSelectedNodeInWorkbench());
  $("btnCompareNodeSideBySide").addEventListener("click", () => compareSelectedFamilyNode());
  $("btnPruneNode").addEventListener("click", () => pruneSelectedNode());
  $("btnSaveFamily").addEventListener("click", () => saveActiveFamily());
  $("btnEvoRandSeed").addEventListener("click", () => {
    $("evo_seed").value = String(Math.floor(Math.random() * 90000) + 100);
  });
  $("btnLoadSavedFamily").addEventListener("click", () => {
    const slug = $("savedFamilySelect").value;
    if (slug) loadSavedFamilyBySlug(slug, true);
  });
  $("cogSearchInput").addEventListener("input", () => {
    clearTimeout(state.cogTimer);
    state.cogTimer = setTimeout(async () => {
      if (!state.family) return;
      const q = $("cogSearchInput").value.trim();
      const res = await fetch(`/api/family/${encodeURIComponent(state.family.family_id)}/cognates?q=${encodeURIComponent(q)}&limit=60`);
      if (res.ok) renderCognateTable(await res.json());
    }, 180);
  });
}

// ---------------------------------------------------------------------------
// Side-by-Side Language Comparison (Family Sisters, Proto vs Daughter, Any 2)
// ---------------------------------------------------------------------------

function encodeCompareSpec(spec) {
  return JSON.stringify(spec);
}

function parseCompareSpec(val) {
  try {
    return JSON.parse(val);
  } catch (_) {
    return null;
  }
}

function refreshCompareSelectors(forceValA = null, forceValB = null) {
  const selA = $("cmpSelectA");
  const selB = $("cmpSelectB");
  if (!selA || !selB) return;

  const prevA = forceValA || selA.value;
  const prevB = forceValB || selB.value;

  const groups = [];
  const flatOpts = [];

  if (state.family?.nodes?.length) {
    const fOpts = state.family.nodes.map((n) => {
      const val = encodeCompareSpec({ kind: "family_node", family_id: state.family.family_id, id: n.node_id });
      const label = `${n.name} — ${n.branch_label || "Proto"} (Yr ${n.total_centuries * 100})`;
      flatOpts.push(val);
      return `<option value="${esc(val)}">${esc(label)}</option>`;
    });
    groups.push(`<optgroup label="🌳 Family Tree: ${esc(state.family.family_name)}">${fOpts.join("")}</optgroup>`);
  }

  if (state.langId && state.summary) {
    const val = encodeCompareSpec({ kind: "active", id: state.langId, family_id: "" });
    flatOpts.push(val);
    groups.push(`<optgroup label="⚡ Active Workbench"><option value="${esc(val)}">${esc(state.summary.name)} (Active · seed ${esc(state.summary.seed)})</option></optgroup>`);
  }

  const saved = state.savedLanguages || [];
  if (saved.length) {
    const sOpts = saved.map((s) => {
      const val = encodeCompareSpec({ kind: "saved", id: s.slug, family_id: "" });
      flatOpts.push(val);
      return `<option value="${esc(val)}">${esc(s.name)} (${esc(s.slug)})</option>`;
    });
    groups.push(`<optgroup label="💾 Saved Languages">${sOpts.join("")}</optgroup>`);
  }

  const html = groups.join("");
  selA.innerHTML = html;
  selB.innerHTML = html;

  // Preserve selections if still valid; otherwise default smartly to Proto vs First Daughter (or first 2 distinct options!)
  if (prevA && flatOpts.includes(prevA)) {
    selA.value = prevA;
  } else if (flatOpts.length >= 1) {
    selA.value = flatOpts[0];
  }

  if (prevB && flatOpts.includes(prevB)) {
    selB.value = prevB;
  } else if (flatOpts.length >= 2) {
    selB.value = flatOpts[1];
  } else if (flatOpts.length === 1) {
    selB.value = flatOpts[0];
  }

  const quickBtn = $("btnCmpQuickFamily");
  if (quickBtn) {
    const famNodes = state.family?.nodes?.length || 0;
    quickBtn.style.display = (state.family && famNodes < 2) ? "" : "none";
  }
}

function compareSelectedFamilyNode() {
  if (!state.family?.nodes?.length) return;
  const nd = state.family.nodes.find((n) => n.node_id === state.selectedNodeId) || state.family.nodes[0];
  const famId = state.family.family_id;
  let idA = nd.parent_id || state.family.root_node_id;
  let idB = nd.node_id;
  if (idA === idB && state.family.nodes.length >= 2) {
    idB = state.family.nodes[1].node_id;
  }
  const valA = encodeCompareSpec({ kind: "family_node", family_id: famId, id: idA });
  const valB = encodeCompareSpec({ kind: "family_node", family_id: famId, id: idB });
  refreshCompareSelectors(valA, valB);
  switchMainTab("compare");
  runComparison();
}

async function runComparison() {
  const specA = parseCompareSpec($("cmpSelectA")?.value);
  const specB = parseCompareSpec($("cmpSelectB")?.value);
  if (!specA || !specB) return;

  const btn = $("btnRunCompare");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ Comparing…";
  }
  try {
    const passage = $("cmpTransInput")?.value?.trim() || "";
    const query = $("cmpLexSearch")?.value?.trim() || "";
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_a: specA, source_b: specB, query, passage }),
    });
    const d = await res.json();
    if (!res.ok) {
      toast("Compare error: " + (d.detail || "failed"));
      return;
    }
    state.compareData = d;
    renderComparison(d);
  } catch (err) {
    toast("Compare error: " + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "⚖️ Compare";
    }
  }
}

function renderComparison(d) {
  $("cmpContentArea").style.display = "block";
  const la = d.a;
  const lb = d.b;

  // 1. Family Divergence Banner
  const banner = $("cmpFamilyBanner");
  if (d.same_family && d.family_relation) {
    const fr = d.family_relation;
    const relTitle = {
      ancestor_to_descendant: `Direct Evolution: ${la.name} → ${lb.name} (+${fr.total_divergence_centuries * 100} yrs)`,
      descendant_to_ancestor: `Reverse Evolution: ${lb.name} → ${la.name} (+${fr.total_divergence_centuries * 100} yrs)`,
      sister_branches: `Sister Branches from ${fr.lca_name} (${fr.total_divergence_centuries * 100} yrs combined divergence)`,
      same_node: `Same Language Node (${la.name}) — select a daughter or sister branch in Language B!`,
    }[fr.relation] || fr.relation;

    const lawList = (laws, label) =>
      laws?.length
        ? `<div style="margin-top:6px;"><strong>${esc(label)} sound laws:</strong> ${laws.map((r) => `<span class="badge">${esc(r.name)} <code>${esc(r.notation)}</code></span>`).join(" ")}</div>`
        : "";
    const gramList = (gs, label) =>
      gs?.length
        ? `<div style="margin-top:4px;font-size:11.5px;color:var(--muted);"><strong>${esc(label)} grammar drift:</strong> ${gs.map((g) => esc(g)).join(" · ")}</div>`
        : "";

    banner.innerHTML = `
      <div class="cmp-banner">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
          <strong>🌳 Same Family (${esc(fr.family_name)}): ${esc(relTitle)}</strong>
          <span class="badge badge-teal">Core Cognate Retention: ${d.cognate_overlap_pct}%</span>
        </div>
        ${lawList(fr.laws_a, la.name)}
        ${lawList(fr.laws_b, lb.name)}
        ${gramList(fr.grammar_changes_a, la.name)}
        ${gramList(fr.grammar_changes_b, lb.name)}
      </div>
    `;
    banner.style.display = "block";
  } else {
    banner.innerHTML = `
      <div class="cmp-banner" style="border-color:rgba(224,176,92,.35);background:rgba(224,176,92,.06);">
        <strong>⚖️ Cross-Family Typological Comparison:</strong> Comparing <strong>${esc(la.name)}</strong> (${esc(la.meta.branch_label || "")}) vs. <strong>${esc(lb.name)}</strong> (${esc(lb.meta.branch_label || "")}).
        <span style="color:var(--muted);margin-left:6px;">Tip: evolve daughters in the <strong>🌳 Family Tree</strong> tab to compare Proto vs. Daughters or Sister branches side by side!</span>
      </div>
    `;
    banner.style.display = "block";
  }

  // 2. Side-by-Side Identity Headers
  const renderSideHeader = (side, tag, cls) => `
    <div class="cmp-side-card ${cls}">
      <div class="cmp-side-label">${esc(tag)} · ${esc(side.meta?.branch_label || "")}${side.meta?.total_centuries ? ` · Yr +${side.meta.total_centuries * 100}` : ""}</div>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
        <span class="word-em" style="font-size:21px;">${esc(side.name)}</span>
        <span>${formatIpaPair(side.endonym_ipa, side.endonym_phonetic)}</span>
        ${ipaBtn(speakTarget(side.endonym_ipa, side.endonym_phonetic), false, "Listen")}
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px;">
        ${(side.badges || []).map((b, i) => `<span class="badge ${i < 2 ? "badge-accent" : ""}">${esc(b)}</span>`).join("")}
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.8px;color:var(--muted);">
        <span><strong>PHOIBLE:</strong> ${side.phonology.metrics.coherence_score}/100</span>
        <span><strong>Bits/syl:</strong> ${side.phonotactics.bits_per_syllable}</span>
        <span><strong>WALS:</strong> ${side.syntax.wals_harmony_score}/100</span>
        <span><strong>Mean word:</strong> ${side.lexicon_analytics.mean_chars} ch (${side.lexicon_analytics.mean_syllables} syl)</span>
      </div>
    </div>
  `;
  $("cmpHeadersWrap").innerHTML = renderSideHeader(la, "Language A", "cmp-side-a") + renderSideHeader(lb, "Language B", "cmp-side-b");

  // 3. Live Parallel Translated Passage
  if (d.translated_passage) {
    renderCompareTranslation({ name_a: la.name, name_b: lb.name, ...d.translated_passage });
  }

  // 4. Side-by-Side Aligned Showcase Sentences
  const exs = d.aligned_examples || [];
  $("cmpExCountBadge").textContent = `${exs.length} parallel sentences`;
  $("cmpExamplesWrap").innerHTML = exs.map((row) => `
    <div class="cmp-pair-row">
      <div class="cmp-pair-head">
        <span><span class="badge">${esc(row.category)}</span> <strong style="margin-left:6px;">“${esc(row.english)}”</strong></span>
      </div>
      <div class="cmp-pair-cols">
        <div class="cmp-pair-cell">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">
            <span style="font-size:11px;font-weight:700;color:var(--accent);">${esc(la.name)}</span>
            ${ipaBtn(speakTarget(row.a.ipa, row.a.phonetic_ipa), true, "A")}
          </div>
          <div class="example-ortho" style="font-size:15.5px;">${esc(row.a.ortho)}</div>
          <div style="margin:2px 0;">${formatIpaPair(row.a.ipa, row.a.phonetic_ipa)}</div>
          <div class="seg-txt">${esc(row.a.segmented)}</div>
          <div class="gloss-txt">${esc(row.a.gloss)}</div>
        </div>
        <div class="cmp-pair-cell">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px;">
            <span style="font-size:11px;font-weight:700;color:var(--teal);">${esc(lb.name)}</span>
            ${ipaBtn(speakTarget(row.b.ipa, row.b.phonetic_ipa), true, "B")}
          </div>
          <div class="example-ortho" style="font-size:15.5px;">${esc(row.b.ortho)}</div>
          <div style="margin:2px 0;">${formatIpaPair(row.b.ipa, row.b.phonetic_ipa)}</div>
          <div class="seg-txt">${esc(row.b.segmented)}</div>
          <div class="gloss-txt">${esc(row.b.gloss)}</div>
        </div>
      </div>
    </div>
  `).join("");

  // 5. Core Vocabulary & Cognate Table
  renderCompareLexiconTable(d.lexicon_rows || [], d.cognate_overlap_pct, d.same_family, la.name, lb.name);

  // 6. Phoneme Inventory Diff
  const pd = d.phoneme_diff || {};
  const renderPhonPills = (arr, isV) =>
    arr?.length
      ? arr.map((p) => `<span class="phoneme-cell playable" data-speak-ipa="/${esc(p.ipa)}${isV ? "" : "a"}/" title="Click to hear /${esc(p.ipa)}${isV ? "" : "a"}/"><span class="p-ipa">${esc(p.ipa)}</span><span class="p-orth">⟨${esc(p.ortho)}⟩</span></span>`).join("")
      : `<span style="color:var(--muted);font-size:12px;">none</span>`;
  $("cmpPhonemeDiffWrap").innerHTML = `
    <div class="cmp-phon-group">
      <div class="cmp-phon-box">
        <div class="pos-asym-title" style="color:var(--accent);">Only in ${esc(la.name)} (${(pd.consonants_only_a?.length || 0)}C · ${(pd.vowels_only_a?.length || 0)}V)</div>
        <div style="margin-bottom:6px;">${renderPhonPills(pd.consonants_only_a, false)}</div>
        <div>${renderPhonPills(pd.vowels_only_a, true)}</div>
      </div>
      <div class="cmp-phon-box">
        <div class="pos-asym-title" style="color:var(--muted);">Shared Phonemes (${(pd.consonants_shared?.length || 0)}C · ${(pd.vowels_shared?.length || 0)}V)</div>
        <div style="margin-bottom:6px;">${renderPhonPills(pd.consonants_shared, false)}</div>
        <div>${renderPhonPills(pd.vowels_shared, true)}</div>
      </div>
      <div class="cmp-phon-box">
        <div class="pos-asym-title" style="color:var(--teal);">Only in ${esc(lb.name)} (${(pd.consonants_only_b?.length || 0)}C · ${(pd.vowels_only_b?.length || 0)}V)</div>
        <div style="margin-bottom:6px;">${renderPhonPills(pd.consonants_only_b, false)}</div>
        <div>${renderPhonPills(pd.vowels_only_b, true)}</div>
      </div>
    </div>
  `;

  // 7. Grammar & Typology Diff Table
  renderCompareGrammarDiff(d);

  // 8. Surface Allophony Rules Side-by-Side
  const renderAlloCol = (side, cls) => {
    const rules = side.phonotactics?.allophonic_rules || [];
    return `
      <div class="cmp-side-card ${cls}">
        <div class="cmp-side-label">${esc(side.name)} · ${rules.length} rule${rules.length === 1 ? "" : "s"}</div>
        ${rules.length
          ? rules.map((r) => `
              <div style="padding:6px 0;border-bottom:1px solid var(--border);font-size:12px;">
                <strong>${esc(r.name)}</strong> <code class="ipa-surface">${esc(r.notation)}</code>
                ${(r.examples || []).length
                  ? `<div style="margin-top:3px;">${r.examples.slice(0, 2).map((e) => `<span class="allo-ex-pill"><strong>${esc(e.word)}</strong> ${formatIpaPair(e.phonemic, e.phonetic)} ${ipaBtn(speakTarget(e.phonemic, e.phonetic))}</span>`).join("")}</div>`
                  : ""}
              </div>
            `).join("")
          : `<p style="color:var(--muted);font-size:12px;margin:4px 0 0;">No surface allophony rules (<code>/X/ = [X]</code>).</p>`
        }
      </div>
    `;
  };
  $("cmpAlloDiffWrap").innerHTML = renderAlloCol(la, "cmp-side-a") + renderAlloCol(lb, "cmp-side-b");

  // 9. Side-by-Side Paradigms (Same Noun, Same Verb, Pronouns)
  const ap = d.aligned_paradigms || {};
  const renderDeclCol = (nd, langName, cls) => {
    if (!nd?.rows?.length) return "";
    let h = `<div class="cmp-side-card ${cls}"><div class="cmp-side-label">${esc(langName)} · Noun ‘${esc(nd.gloss)}’ (${esc(nd.stem_ortho)})</div>`;
    h += `<div class="table-wrap"><table><thead><tr><th>Case</th>${nd.numbers.map((n) => `<th>${esc(n)}</th>`).join("")}</tr></thead><tbody>`;
    for (const r of nd.rows) {
      h += `<tr><td><strong>${esc(r.case)}</strong></td>`;
      for (const n of nd.numbers) {
        const c = r.forms[n];
        const sp = speakTarget(c.ipa, c.phonetic_ipa);
        h += `<td><span class="word-em">${esc(c.ortho)}</span> ${ipaBtn(sp)}<br/><span class="seg-txt">${esc(c.seg)}</span></td>`;
      }
      h += `</tr>`;
    }
    return h + `</tbody></table></div></div>`;
  };
  const renderConjCol = (vc, langName, cls) => {
    if (!vc?.rows?.length) return "";
    let h = `<div class="cmp-side-card ${cls}"><div class="cmp-side-label">${esc(langName)} · Verb ‘to ${esc(vc.gloss)}’ (${esc(vc.stem_ortho)})</div>`;
    h += `<div class="table-wrap"><table><thead><tr><th>Person</th>${vc.tenses.map((t) => `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>`;
    for (const r of vc.rows) {
      h += `<tr><td><strong>${esc(r.person)}</strong></td>`;
      for (const t of vc.tenses) {
        const c = r.forms[t];
        const sp = speakTarget(c.ipa, c.phonetic_ipa);
        h += `<td><span class="word-em">${esc(c.ortho)}</span> ${ipaBtn(sp)}<br/><span class="seg-txt">${esc(c.seg)}</span></td>`;
      }
      h += `</tr>`;
    }
    return h + `</tbody></table></div></div>`;
  };
  const renderPronCol = (pr, langName, cls) => {
    if (!pr?.rows?.length) return "";
    let h = `<div class="cmp-side-card ${cls}"><div class="cmp-side-label">${esc(langName)} · Personal Pronouns</div>`;
    h += `<div class="table-wrap"><table><thead><tr><th>Person</th>${pr.cases.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>`;
    for (const r of pr.rows) {
      h += `<tr><td><strong>${esc(r.person)}</strong></td>`;
      for (const c of pr.cases) {
        const pc = r.cases[c];
        h += `<td><span class="word-em">${esc(pc.ortho)}</span> ${ipaBtn(speakTarget(pc.ipa, pc.phonetic_ipa))}</td>`;
      }
      h += `</tr>`;
    }
    return h + `</tbody></table></div></div>`;
  };

  $("cmpParadigmsWrap").innerHTML = `
    <h3 style="margin-top:0;">Noun Declension — ‘${esc(ap.noun_gloss || "noun")}’</h3>
    <div class="cmp-split">${renderDeclCol(ap.noun_a, la.name, "cmp-side-a")}${renderDeclCol(ap.noun_b, lb.name, "cmp-side-b")}</div>
    <h3>Verb Conjugation — ‘to ${esc(ap.verb_gloss || "verb")}’</h3>
    <div class="cmp-split">${renderConjCol(ap.verb_a, la.name, "cmp-side-a")}${renderConjCol(ap.verb_b, lb.name, "cmp-side-b")}</div>
    <h3>Personal Pronouns</h3>
    <div class="cmp-split">${renderPronCol(ap.pronouns_a, la.name, "cmp-side-a")}${renderPronCol(ap.pronouns_b, lb.name, "cmp-side-b")}</div>
  `;
}

function renderCompareGrammarDiff(d) {
  const onlyDiff = $("cmpOnlyDiffs")?.checked;
  const rows = d.grammar_diff || [];
  const changedCount = rows.filter((r) => r.changed).length;
  $("cmpDiffCountBadge").textContent = `${changedCount} of ${rows.length} features differ`;
  const shown = onlyDiff ? rows.filter((r) => r.changed) : rows;
  $("cmpGrammarDiffWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th style="width:120px;">Layer</th>
          <th style="width:185px;">Feature</th>
          <th>${esc(d.a.name)} (A)</th>
          <th>${esc(d.b.name)} (B)</th>
        </tr>
      </thead>
      <tbody>
        ${shown.map((r) => `
          <tr class="${r.changed ? "cmp-diff-row-changed" : ""}">
            <td><span class="badge">${esc(r.section)}</span></td>
            <td><strong>${esc(r.label)}</strong></td>
            <td>${esc(r.a)}</td>
            <td>${esc(r.b)}</td>
          </tr>
        `).join("") || `<tr><td colspan="4" style="color:var(--muted);">No grammatical differences — both sides are identical!</td></tr>`}
      </tbody>
    </table>
  `;
}

function renderCompareLexiconTable(rows, cogPct, sameFamily, nameA, nameB) {
  const onlyDiff = $("cmpOnlyDiffs")?.checked;
  $("cmpCogBadge").textContent = sameFamily
    ? `${cogPct}% cognate retention (${rows.length} shown)`
    : `${rows.length} words compared`;
  const shown = onlyDiff ? rows.filter((r) => !r.same_form) : rows;
  $("cmpLexWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>English</th>
          <th>POS</th>
          <th>${esc(nameA)} (A)</th>
          <th>${esc(nameB)} (B)</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        ${shown.map((r) => `
          <tr class="${!r.same_form ? "cmp-diff-row-changed" : ""}">
            <td><strong>${esc(r.gloss)}</strong></td>
            <td><code>${esc(r.pos)}</code></td>
            <td>
              <span class="word-em">${esc(r.a.ortho)}</span> ${ipaBtn(speakTarget(r.a.ipa, r.a.phonetic_ipa))}<br/>
              ${formatIpaPair(r.a.ipa, r.a.phonetic_ipa)}
              <span class="gloss-txt" style="margin-left:4px;">(${esc(r.a.morpheme_gloss)})</span>
            </td>
            <td>
              <span class="word-em">${esc(r.b.ortho)}</span> ${ipaBtn(speakTarget(r.b.ipa, r.b.phonetic_ipa))}<br/>
              ${formatIpaPair(r.b.ipa, r.b.phonetic_ipa)}
              <span class="gloss-txt" style="margin-left:4px;">(${esc(r.b.morpheme_gloss)})</span>
            </td>
            <td><span class="cmp-status-pill cmp-st-${esc(r.status)}">${esc(r.status.replace("_", " "))}</span></td>
          </tr>
        `).join("") || `<tr><td colspan="5" style="color:var(--muted);">No matching words.</td></tr>`}
      </tbody>
    </table>
  `;
}

function renderCompareTranslation(tr) {
  const wrap = $("cmpTransOutput");
  if (!wrap || !tr?.pairs?.length) return;
  const fullPlayA = speakTarget(tr.a.full_ipa, tr.a.full_phonetic_ipa);
  const fullPlayB = speakTarget(tr.b.full_ipa, tr.b.full_phonetic_ipa);
  wrap.innerHTML = `
    <div class="cmp-split" style="margin-bottom:10px;">
      <div class="cmp-side-card cmp-side-a">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
          <span class="cmp-side-label" style="margin:0;">${esc(tr.name_a)} — Full Passage</span>
          ${ipaBtn(fullPlayA, false, "Play A")}
        </div>
        <div style="font-size:15.5px;font-weight:600;color:#f4f7ff;">${esc(tr.a.full_ortho)}</div>
        <div class="ipa-surface" style="margin-top:3px;font-size:11.5px;">${esc(tr.a.full_phonetic_ipa || tr.a.full_ipa)}</div>
      </div>
      <div class="cmp-side-card cmp-side-b">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
          <span class="cmp-side-label" style="margin:0;">${esc(tr.name_b)} — Full Passage</span>
          ${ipaBtn(fullPlayB, false, "Play B")}
        </div>
        <div style="font-size:15.5px;font-weight:600;color:#f4f7ff;">${esc(tr.b.full_ortho)}</div>
        <div class="ipa-surface" style="margin-top:3px;font-size:11.5px;">${esc(tr.b.full_phonetic_ipa || tr.b.full_ipa)}</div>
      </div>
    </div>
    ${tr.pairs.map((p) => `
      <div class="cmp-pair-row">
        <div class="cmp-pair-head"><strong>“${esc(p.english)}”</strong></div>
        <div class="cmp-pair-cols">
          <div class="cmp-pair-cell">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span class="word-em">${esc(p.a.ortho)}</span>
              ${ipaBtn(speakTarget(p.a.ipa, p.a.phonetic_ipa), true, "A")}
            </div>
            <div>${formatIpaPair(p.a.ipa, p.a.phonetic_ipa)}</div>
            <div class="gloss-txt">${esc(p.a.gloss)}</div>
          </div>
          <div class="cmp-pair-cell">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span class="word-em">${esc(p.b.ortho)}</span>
              ${ipaBtn(speakTarget(p.b.ipa, p.b.phonetic_ipa), true, "B")}
            </div>
            <div>${formatIpaPair(p.b.ipa, p.b.phonetic_ipa)}</div>
            <div class="gloss-txt">${esc(p.b.gloss)}</div>
          </div>
        </div>
      </div>
    `).join("")}
  `;
}

function wireCompareControls() {
  $("btnRunCompare")?.addEventListener("click", () => runComparison());
  $("cmpSelectA")?.addEventListener("change", () => runComparison());
  $("cmpSelectB")?.addEventListener("change", () => runComparison());
  $("btnCmpSwap")?.addEventListener("click", () => {
    const a = $("cmpSelectA").value;
    const b = $("cmpSelectB").value;
    $("cmpSelectA").value = b;
    $("cmpSelectB").value = a;
    runComparison();
  });
  $("cmpOnlyDiffs")?.addEventListener("change", () => {
    if (!state.compareData) return;
    renderCompareGrammarDiff(state.compareData);
    renderCompareLexiconTable(
      state.compareData.lexicon_rows || [],
      state.compareData.cognate_overlap_pct,
      state.compareData.same_family,
      state.compareData.a.name,
      state.compareData.b.name,
    );
  });
  $("btnCmpQuickFamily")?.addEventListener("click", async () => {
    await quickSplit3Daughters();
    if (state.family?.nodes?.length >= 2) {
      const valA = encodeCompareSpec({ kind: "family_node", family_id: state.family.family_id, id: state.family.nodes[0].node_id });
      const valB = encodeCompareSpec({ kind: "family_node", family_id: state.family.family_id, id: state.family.nodes[1].node_id });
      refreshCompareSelectors(valA, valB);
      runComparison();
    }
  });
  $("btnCmpTranslate")?.addEventListener("click", async () => {
    const specA = parseCompareSpec($("cmpSelectA")?.value);
    const specB = parseCompareSpec($("cmpSelectB")?.value);
    const text = $("cmpTransInput")?.value?.trim();
    if (!specA || !specB || !text) return;
    const res = await fetch("/api/compare/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_a: specA, source_b: specB, text }),
    });
    if (res.ok) renderCompareTranslation(await res.json());
  });
  $("cmpLexSearch")?.addEventListener("input", () => {
    clearTimeout(state.cmpLexTimer);
    state.cmpLexTimer = setTimeout(async () => {
      const specA = parseCompareSpec($("cmpSelectA")?.value);
      const specB = parseCompareSpec($("cmpSelectB")?.value);
      if (!specA || !specB || !state.compareData) return;
      const q = $("cmpLexSearch").value.trim();
      const res = await fetch("/api/compare/lexicon", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_a: specA, source_b: specB, q, limit: 60 }),
      });
      if (res.ok) {
        const lx = await res.json();
        state.compareData.lexicon_rows = lx.rows;
        state.compareData.cognate_overlap_pct = lx.cognate_overlap_pct;
        renderCompareLexiconTable(lx.rows, lx.cognate_overlap_pct, lx.same_family, state.compareData.a.name, state.compareData.b.name);
      }
    }, 180);
  });
}

init();
