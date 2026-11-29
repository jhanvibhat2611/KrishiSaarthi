'use strict';
const labels = {wheat:'Wheat / गेहूँ', barley:'Barley / जौ', maize:'Maize / मक्का (check season)', chickpea:'Chickpea / चना', mustard:'Rapeseed–mustard / सरसों'};
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
async function loadCatalog() {
  const status = document.querySelector('#catalog-status');
  try {
    const response = await fetch('/api/sources');
    if (!response.ok) throw new Error('Unavailable');
    const data = await response.json();
    if (!data.available) {
      status.textContent = 'The real local collection is unavailable. No demo counts or source records have been substituted.';
      return;
    }
    status.textContent = `${data.version} · ${data.passage_count} passages · ${data.documents.length} source publication(s)`;
    document.querySelector('#catalog-review').textContent = data.curation;
    for (const c of data.crops) {
      if (!Object.hasOwn(labels, c.id)) continue;
      const card = node('article', undefined, 'crop-card');
      card.append(node('span', `${c.passage_count} PASSAGES`, 'tag'), node('h3', labels[c.id]), node('p', c.coverage));
      if (c.topics.length) {
        const topics = node('details');
        topics.append(node('summary', 'Recorded section topics'));
        const list = node('ul');
        for (const topic of c.topics) list.append(node('li', topic.replaceAll('_', ' ')));
        topics.append(list); card.append(topics);
      }
      const link = node('a', 'Search this crop →', 'crop-search');
      link.href = `/#crop=${encodeURIComponent(c.id)}`;
      card.append(link); document.querySelector('#crop-cards').append(card);
    }
    for (const d of data.documents) {
      const card = node('article', undefined, 'evidence-card');
      card.append(node('h3', d.filename));
      const list = node('dl');
      for (const [label, value] of [['Publisher', d.publisher], ['Publication date', d.publication_date], ['Language', d.language], ['Date provenance', d.source_date_note], ['Applicability', (d.geographic_applicability || []).join('; ')], ['Document ID', d.document_id], ['License status', d.license_status], ['Reuse restrictions', d.copyright_restrictions]]) {
        list.append(node('dt', label), node('dd', value || 'Not recorded'));
      }
      card.append(list);
      if (d.source_url) {
        try {
          const url = new URL(d.source_url);
          if (['https:', 'http:'].includes(url.protocol)) {
            const link = node('a', 'Original publisher source ↗');
            link.href = url.href; link.target = '_blank'; link.rel = 'noopener noreferrer'; card.append(link);
          }
        } catch (_) { /* Do not turn malformed metadata into a link. */ }
      }
      document.querySelector('#publications').append(card);
    }
    const fingerprint = node('details');
    fingerprint.append(node('summary', 'Application snapshot fingerprint'), node('p', data.corpus_fingerprint, 'fingerprint'));
    document.querySelector('#publications').append(fingerprint);
  } catch (_) {
    document.querySelector('#crop-cards').replaceChildren();
    document.querySelector('#publications').replaceChildren();
    status.textContent = 'Source metadata could not be loaded. Check the local backend and reload this page.';
  }
}
loadCatalog();
