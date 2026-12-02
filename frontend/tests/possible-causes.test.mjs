import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const vite = await createServer({
  appType: 'custom',
  logLevel: 'silent',
  server: { middlewareMode: true },
})
const { DiagnosisResult } = await vite.ssrLoadModule('/src/App.tsx')
after(() => vite.close())

function response(possible_causes, sources = []) {
  return {
    status: 'ok',
    image_status: 'suitable',
    indicator: {
      label_id: 'malfunction_indicator',
      display_name: 'Malfunction indicator lamp (check engine)',
      confidence: 'high',
      visible_colour: 'amber',
      state: 'steady',
      visual_evidence: 'An engine-shaped symbol is illuminated.',
      meaning: 'A monitored system has reported a malfunction.',
      severity: 'medium',
      recommended_action: 'Arrange a diagnostic inspection.',
      possible_causes,
      sources,
    },
    clarification_questions: [],
    message: 'Indicator matched to the local reference catalogue.',
    safety_disclaimer: 'Consult the vehicle owner’s manual.',
    metadata: {
      strategy: 'ordinary',
      model: 'gemini-3.5-flash-lite',
      prompt_version: '1.0',
      temperature: 0,
      latency_ms: 1,
      few_shot_examples_used: true,
      few_shot_example_count: 4,
      demonstration_ids: [],
      prompt_mode: 'ordinary_few_shot',
    },
  }
}

test('renders possible causes separately with their source links and caveat', () => {
  const markup = renderToStaticMarkup(React.createElement(DiagnosisResult, {
    response: response([{
      description: 'A loose fuel tank cap is listed as an initial check.',
      source_title: '2021 Toyota Highlander Hybrid Owner’s Manual',
      source_url: 'https://www.toyota.com/owners/manual',
    }]),
  }))

  assert.match(markup, /Possible underlying causes/)
  assert.match(markup, /not confirmed causes for this vehicle/)
  assert.match(markup, /A loose fuel tank cap is listed as an initial check\./)
  assert.match(markup, /href="https:\/\/www\.toyota\.com\/owners\/manual"/)
  assert.match(markup, /Source: 2021 Toyota Highlander Hybrid Owner’s Manual/)
  assert.match(markup, /Meaning/)
})

test('omits the possible-causes section when there are no sourced causes', () => {
  const markup = renderToStaticMarkup(React.createElement(DiagnosisResult, {
    response: response([]),
  }))

  assert.doesNotMatch(markup, /Possible underlying causes/)
})

test('renders typed indicator references in the reference information section', () => {
  const markup = renderToStaticMarkup(React.createElement(DiagnosisResult, {
    response: response([], [{
      title: '2024 Toyota Highlander Owner\'s Manual',
      url: 'https://www.toyota.com/owners/manual',
      source_type: 'manufacturer_manual',
    }, {
      title: 'Original dataset ground-truth record 1234',
      url: null,
      source_type: 'dataset_ground_truth',
    }]),
  }))

  assert.match(markup, /Reference information/)
  assert.match(markup, /Manufacturer manual/)
  assert.match(markup, /href="https:\/\/www\.toyota\.com\/owners\/manual"/)
  assert.match(markup, /Original dataset ground truth/)
  assert.match(markup, /Original dataset ground-truth record 1234/)
})
