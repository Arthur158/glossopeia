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
      verb_agreement: $("m_verb_agreement").value,
      tense_system: $("m_tense_system").value,
      aspect_system: $("m_aspect_system").value,
      evidentiality: $("m_evidentiality").value,
      clusivity: parseBoolOrAuto($("m_clusivity").value),
      mood_system: $("m_mood_system").value,
      voice_system: $("m_voice_system").value,
    },
    syntax: {
      word_order: $("s_word_order").value,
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
  setSel("m_verb_agreement", m.verb_agreement);
  setSel("m_tense_system", m.tense_system);
  setSel("m_aspect_system", m.aspect_system);
  setSel("m_evidentiality", m.evidentiality);
  setSel("m_clusivity", m.clusivity);
  setSel("m_mood_system", m.mood_system);
  setSel("m_voice_system", m.voice_system);

  const s = cfg.syntax || {};
  setSel("s_word_order", s.word_order);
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
  $("headerLangIpa").textContent = d.endonym_ipa;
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
      cHtml += `<td>${segs.map((c) => `<span class="phoneme-cell"><span class="p-ipa">${esc(c.ipa)}</span><span class="p-orth">⟨${esc(c.ortho)}⟩</span></span>`).join("") || '<span style="color:#4a556c">—</span>'}</td>`;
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
      vHtml += `<td>${segs.map((v) => `<span class="phoneme-cell"><span class="p-ipa">${esc(v.ipa)}</span><span class="p-orth">⟨${esc(v.ortho)}⟩</span></span>`).join("") || '<span style="color:#4a556c">—</span>'}</td>`;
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

  // Syntax
  $("syntaxWrap").innerHTML = `
    <table>
      <tr><td><strong>Clause Order</strong></td><td><code>${esc(s.clause_template)}</code></td></tr>
      <tr><td><strong>NP Template</strong></td><td><code>${esc(s.np_template)}</code></td></tr>
      <tr><td><strong>Compounds</strong></td><td>${esc(s.compound_order)}</td></tr>
      <tr><td><strong>Negation</strong></td><td>${esc(s.negation_strategy)} (<span class="word-em">${esc(s.negation_form)}</span>)</td></tr>
      <tr><td><strong>Polar Question</strong></td><td>${esc(s.polar_question)} (<span class="word-em">${esc(s.question_form)}</span>)</td></tr>
      <tr><td><strong>Copula &amp; Poss.</strong></td><td>Copula: ${esc(s.copula_strategy)} · Poss: ${esc(s.possession_marking)} ${s.alienable_distinction ? "(±alienable)" : ""}</td></tr>
      <tr><td><strong>Agreement &amp; Pro-Drop</strong></td><td>Adj agr: ${esc(s.adjective_agreement)} · Pro-drop: ${s.pro_drop ? "yes" : "no"}</td></tr>
      <tr><td><strong>Discourse &amp; Subord.</strong></td><td><strong>${esc(s.subordination_strategy || "complementizer")}</strong> · Comp: ${esc(s.comparative_strategy || "particle_standard")} · Info: ${esc(s.topic_focus_marking || "none")}</td></tr>
      <tr><td><strong>Split Erg. &amp; Sandhi</strong></td><td>Split-ERG: ${esc(s.split_ergativity || "none")} · External Sandhi: <strong>${esc(s.external_sandhi || "none")}</strong></td></tr>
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
  $("morphMetaWrap").innerHTML = `
    <div style="display:flex; flex-wrap:wrap; gap:10px; font-size:12.5px;">
      <span><strong>Type:</strong> ${esc(m.morph_type)}</span>
      <span><strong>Inflection:</strong> ${esc(m.inflection_strategy)} (${Math.round((m.stem_modification_rate || 0) * 100)}% stem variation)</span>
      <span><strong>Affixes:</strong> ${esc(m.affix_position)}</span>
      <span><strong>Locus:</strong> ${esc(m.locus_of_marking)}</span>
      <span><strong>Alignment:</strong> ${esc(m.alignment)}</span>
      <span><strong>Genders:</strong> ${m.genders?.length ? esc(m.genders.join(", ")) : "none"}</span>
      <span><strong>Definiteness:</strong> ${esc(m.definiteness)} ${m.definite_marker ? `(${esc(m.definite_marker)})` : ""}</span>
      <span><strong>Verb Agreement:</strong> ${esc(m.verb_agreement)} ${m.clusivity ? "(+Clusivity)" : ""}</span>
      <span><strong>Evidentiality:</strong> ${m.evidentials?.length ? esc(m.evidentials.join(", ")) : "none"}</span>
    </div>
    ${mutRulesHtml}
  `;

  // Noun Declension
  const nd = d.paradigms.noun_declensions?.[0];
  if (nd) {
    let html = `<p style="margin:0 0 6px;font-size:12.5px;color:var(--muted);"><em>${esc(nd.gloss)}</em> (<span class="word-em">${esc(nd.stem_ortho)}</span> <span class="ipa">${esc(nd.stem_ipa)}</span>${nd.gender ? `, ${esc(nd.gender)}` : ""})</p>`;
    html += `<table><thead><tr><th>Case</th>${nd.numbers.map((n) => `<th>${esc(n)}</th>`).join("")}</tr></thead><tbody>`;
    for (const r of nd.rows) {
      html += `<tr><td><strong>${esc(r.case)}</strong> <span style="color:var(--muted);font-size:11px;">${esc(r.case_name)}</span></td>`;
      for (const n of nd.numbers) {
        const cell = r.forms[n];
        html += `<td><span class="word-em">${esc(cell.ortho)}</span><br/><span class="seg-txt">${esc(cell.seg)}</span></td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    $("nounDeclWrap").innerHTML = html;
  }

  // Verb Conjugation
  const vc = d.paradigms.verb_conjugation;
  if (vc) {
    let html = `<p style="margin:0 0 6px;font-size:12.5px;color:var(--muted);"><em>to ${esc(vc.gloss)}</em> (<span class="word-em">${esc(vc.stem_ortho)}</span> <span class="ipa">${esc(vc.stem_ipa)}</span>)</p>`;
    html += `<table><thead><tr><th>Person</th>${vc.tenses.map((t) => `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>`;
    for (const r of vc.rows) {
      html += `<tr><td><strong>${esc(r.person)}</strong></td>`;
      for (const t of vc.tenses) {
        const cell = r.forms[t];
        html += `<td><span class="word-em">${esc(cell.ortho)}</span><br/><span class="seg-txt">${esc(cell.seg)}</span></td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    $("verbConjWrap").innerHTML = html;

    if (vc.tame_showcase?.length) {
      $("tameShowcaseWrap").innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:6px;">` +
        vc.tame_showcase.map((x) => `<span class="badge"><strong>${esc(x.label)}</strong>: ${esc(x.ortho)} <span class="gloss-txt">(${esc(x.gloss)})</span></span>`).join("") +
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
        html += `<td><span class="word-em">${esc(r.cases[c].ortho)}</span> <span class="ipa">${esc(r.cases[c].ipa)}</span></td>`;
      }
      html += `<td><code>${esc(r.possessive_affix)}</code></td></tr>`;
    }
    html += `</tbody></table>`;
    $("pronounTableWrap").innerHTML = html;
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

  // Numerals
  const nums = d.paradigms.numerals;
  $("numeralWrap").innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:8px;">` +
    (nums?.rows || []).map((r) => `<span class="phoneme-cell"><strong style="color:var(--muted);">${esc(r.gloss)}</strong> <span class="p-orth">${esc(r.ortho)}</span> <span class="gloss-txt">${esc(r.morpheme_gloss)}</span></span>`).join("") +
    `</div>`;
}

function renderExampleCard(ex) {
  return `
    <div class="example-card">
      <div class="example-cat">${esc(ex.category)}</div>
      <div class="example-ortho">${esc(ex.ortho)}</div>
      <div class="example-ipa">${esc(ex.ipa)}</div>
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
      meta.innerHTML = `<strong>${esc(prof.word_order || "")}</strong> · Subord: <code>${esc(prof.subordination || "")}</code> · Comp: <code>${esc(prof.comparative || "")}</code>` +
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
      segmented: s.segmented,
      gloss: s.gloss,
      english: s.english,
    })).join("");
    out.innerHTML = `
      <div style="padding:12px 14px; border-radius:9px; border:1px solid rgba(224,176,92,.35); background:rgba(224,176,92,.06); margin-bottom:12px;">
        <div style="font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--accent); font-weight:700; margin-bottom:4px;">Full Translated Passage (${esc(state.summary?.name || "")})</div>
        <div style="font-size:17px; font-weight:600; color:#f4f7ff; line-height:1.55;">${esc(d.full_ortho)}</div>
        <div class="ipa" style="margin-top:4px; font-size:12px; opacity:.85;">${esc(d.full_ipa)}</div>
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
      <td><span class="ipa">${esc(w.ipa)}</span></td>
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
  $("wmIpa").textContent = w.ipa;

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
      w.inflections.map((inf) => `<tr><td><strong>${esc(inf.label)}</strong></td><td><span class="word-em">${esc(inf.sg)}</span></td><td>${esc(inf.pl)}</td><td><span class="ipa">${esc(inf.ipa)}</span></td></tr>`).join("") +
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
      oblique_adp: $("cmp_obl_adp").value,
      oblique_noun: $("cmp_obl_noun").value,
      tense: $("cmp_tense").value,
      aspect: $("cmp_aspect").value,
      mood: $("cmp_mood").value,
      evidential: $("cmp_evid").value,
      voice: $("cmp_voice").value,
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

  // Wire Family Tree controls
  wireFamilyControls();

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

  $("selNodeTitle").textContent = `${nd.name} ${nd.endonym_ipa}`;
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
      html += `<td title="${esc(cell.relation)} (${esc(cell.status)})"><span class="cog-${esc(cell.status)}">${esc(cell.ortho)}</span><br/><span class="ipa" style="font-size:10.5px;">${esc(cell.ipa)}</span></td>`;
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

init();
