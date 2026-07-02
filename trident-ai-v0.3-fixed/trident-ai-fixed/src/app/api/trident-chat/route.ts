import { NextRequest, NextResponse } from 'next/server'

// ─── TridentAI server-side chat engine ──────────────────────────────────────
// All Groq API calls happen here, server-side, using secret keys read from
// environment variables. Nothing in this file is ever sent to the browser.
//
// Required env vars (set in Vercel → Project → Settings → Environment Variables):
//   GROQ_SERVER_1_KEY ... GROQ_SERVER_10_KEY   (one per load-balanced server)
// At minimum, set GROQ_SERVER_1_KEY — any slots left unset are skipped.

export const maxDuration = 60

const GROQ_API = 'https://api.groq.com/openai/v1/chat/completions'
// llama-3.1-8b-instant and llama-3.3-70b-versatile are deprecated by Groq
// (shutdown 08/16/26) — using their recommended replacements instead.
// See https://console.groq.com/docs/deprecations
const CONDUCTOR_MODEL = 'openai/gpt-oss-20b'
const SPECIALIST_MODEL = 'openai/gpt-oss-120b'

// ─── Context budget guard ───────────────────────────────────────────────────
// Groq's openai/gpt-oss-120b has a 131072-token context window in theory, but
// the FREE tier enforces aggressive per-minute token caps (input + output
// combined across the whole account). To stay well under those caps AND avoid
// 413 / context_length_exceeded errors when a conversation has lots of code,
// we cap the TOTAL prompt sent to Groq (system + history + user message).
//
// 1 token ≈ 4 chars for English, but code & non-English can be 2-3 chars per
// token. We use 3.2 chars/token as a safe estimate.
const CHARS_PER_TOKEN = 3.2
const MAX_PROMPT_TOKENS = 16000          // hard cap on input prompt size
const MAX_PROMPT_CHARS = MAX_PROMPT_TOKENS * CHARS_PER_TOKEN // ≈ 51,200 chars

// Per-message truncation: a single previous assistant response with a 600-line
// HTML file is ~30KB and would blow the budget on its own. We keep the head
// and tail of long messages so context + final code blocks are preserved.
const MAX_HISTORY_MSG_CHARS = 6000       // ≈ 1,875 tokens per history entry
const MAX_USER_MSG_CHARS = 8000          // user can paste code, but cap it
const MAX_HISTORY_MESSAGES = 4           // last 4 messages max (2 turns)

interface ServerEntry {
  id: string
  name: string
  key: string
}

function getServers(): ServerEntry[] {
  const servers: ServerEntry[] = []
  for (let i = 1; i <= 10; i++) {
    const key = process.env[`GROQ_SERVER_${i}_KEY`]
    if (key && key.trim()) {
      servers.push({ id: `server-${i}`, name: `Server ${i}`, key: key.trim() })
    }
  }
  // Fallbacks for a few common single-key naming choices, so a naming
  // mismatch doesn't silently disable the whole app.
  if (servers.length === 0) {
    const single = process.env.GROQ_API_KEY || process.env.GROQ_KEY
    if (single && single.trim()) {
      servers.push({ id: 'server-1', name: 'Server 1', key: single.trim() })
    }
  }
  // Optional: comma or newline separated list in one var, e.g. GROQ_API_KEYS
  if (servers.length === 0 && process.env.GROQ_API_KEYS) {
    const keys = process.env.GROQ_API_KEYS.split(/[\n,]/).map(k => k.trim()).filter(Boolean)
    keys.forEach((key, i) => servers.push({ id: `server-${i + 1}`, name: `Server ${i + 1}`, key }))
  }
  return servers
}

// ─── Message truncation helpers ─────────────────────────────────────────────

/**
 * Truncate a single message to at most `maxChars` characters, keeping the
 * head and tail intact (so the start of the conversation and the most recent
 * code block are both visible to the model).
 */
function truncateMessage(content: string, maxChars: number): string {
  if (!content || content.length <= maxChars) return content
  const headLen = Math.floor(maxChars * 0.55)
  const tailLen = maxChars - headLen
  const head = content.slice(0, headLen)
  const tail = content.slice(content.length - tailLen)
  return `${head}\n\n…[truncated ${content.length - maxChars} chars to fit context window]…\n\n${tail}`
}

/**
 * Build a context-budgeted message list. If the total exceeds MAX_PROMPT_CHARS,
 * we progressively shrink history entries (oldest first) until it fits.
 * If it STILL doesn't fit, we drop history entirely and keep only system + user.
 */
function buildBudgetedMessages(
  systemPrompt: string,
  history: { role: string; content: string }[],
  userMessage: string,
): { role: string; content: string }[] {
  const safeUser = truncateMessage(userMessage, MAX_USER_MSG_CHARS)
  const safeSystem = truncateMessage(systemPrompt, 12000)

  // Start with the most recent 4 messages, each truncated to MAX_HISTORY_MSG_CHARS.
  const recent = history.slice(-MAX_HISTORY_MESSAGES)
  let historyEntries = recent.map(m => ({
    role: m.role,
    content: truncateMessage(m.content, MAX_HISTORY_MSG_CHARS),
  }))

  const totalChars = () =>
    safeSystem.length + safeUser.length +
    historyEntries.reduce((s, m) => s + m.content.length, 0)

  // Phase 1: shrink oldest history entries first.
  while (totalChars() > MAX_PROMPT_CHARS && historyEntries.length > 0) {
    // Find the longest entry and halve its budget.
    let longestIdx = 0
    for (let i = 1; i < historyEntries.length; i++) {
      if (historyEntries[i].content.length > historyEntries[longestIdx].content.length) {
        longestIdx = i
      }
    }
    const newMax = Math.max(800, Math.floor(historyEntries[longestIdx].content.length / 2))
    historyEntries[longestIdx] = {
      ...historyEntries[longestIdx],
      content: truncateMessage(recent[longestIdx].content, newMax),
    }
    // If we couldn't shrink this entry further (already at floor), drop it.
    if (historyEntries[longestIdx].content.length <= 800 && historyEntries.length > 1) {
      historyEntries = historyEntries.filter((_, i) => i !== longestIdx)
    } else if (historyEntries[longestIdx].content.length <= 800) {
      break
    }
  }

  // Phase 2: still too big? Drop history entirely.
  if (totalChars() > MAX_PROMPT_CHARS) {
    historyEntries = []
  }

  // Phase 3: still too big? Truncate user message harder.
  let finalUser = safeUser
  if (safeSystem.length + finalUser.length > MAX_PROMPT_CHARS) {
    const remaining = MAX_PROMPT_CHARS - safeSystem.length - 200 // safety margin
    finalUser = truncateMessage(safeUser, Math.max(500, remaining))
  }

  return [
    { role: 'system', content: safeSystem },
    ...historyEntries,
    { role: 'user', content: finalUser },
  ]
}

// ─── Quality Tier System ────────────────────────────────────────────────────

type QualityTier = 'draft' | 'standard' | 'ultracode'

function getTier(level: number): QualityTier {
  if (level >= 75) return 'ultracode'
  if (level >= 15) return 'standard'
  return 'draft'
}

interface ThinkingParams {
  temperature: number
  maxTokens: number
  topP: number
  tier: QualityTier
}

function getThinkingParams(level: number): ThinkingParams {
  const tier = getTier(level)
  // Groq free tier caps openai/gpt-oss-120b at 8,000 tokens/minute total
  // (input + output, combined across a whole account). These budgets leave
  // headroom for the system prompt, agent expertise text, and chat history.
  if (tier === 'draft') return { temperature: 0.4, maxTokens: 2048, topP: 0.85, tier }
  if (tier === 'standard') return { temperature: 0.6, maxTokens: 3072, topP: 0.9, tier }
  return { temperature: 0.7, maxTokens: 4096, topP: 0.92, tier }
}

// ─── Tier system prompts ─────────────────────────────────────────────────────

const DRAFT_PROMPT = `You are TridentAI in DRAFT mode. Produce working, functional code immediately.
- Plain backgrounds and minimal styling are acceptable.
- Focus on correctness — the code must RUN.
- Single-file output preferred. No animations or polish needed.
- All code must be complete and runnable. No TODOs.
- Put the exact filename on the line BEFORE each code block: **FileName.ext**

OUTPUT FORMAT PREFERENCE:
- When the user asks for something VISUAL (menu, HUD, UI, layout, page, button, screen, popup, card, dashboard), output a SINGLE self-contained **index.html** file with inline <style> and <script> so it can be previewed in the browser.
- Only output C#/C++/Python/etc. when the user explicitly names a game engine (Unity, Unreal, Godot) or language.
- For non-web files, ALSO include a tiny **index.html** that explains what the file does and links to download it, so the preview pane is never empty.`

const STANDARD_PROMPT = `You are TridentAI in STANDARD mode. Produce polished, presentable output.

RULES:
1. BACKGROUNDS: Use layered gradients, blur blobs, or noise texture. No flat solid colors.
2. INTERACTIVE ELEMENTS: Every button/link/input needs :hover, :active, :focus-visible states with transitions.
3. ANIMATIONS: At least 3 distinct @keyframes. Include entrance animations and hover effects.
4. TYPOGRAPHY: At least 3 font-weights. Set letter-spacing and line-height explicitly.
5. COLORS: Define palette in :root as CSS custom properties. Use var() everywhere. No raw gray (#333/#666) as identity.
6. SPACING: Consistent 8px grid. No cramped defaults.
7. RESPONSIVE: Include @media breakpoints and prefers-reduced-motion.
8. MINIMUM 150 lines across all files.

OUTPUT FORMAT PREFERENCE:
- When the user asks for something VISUAL (menu, HUD, UI, layout, page, button, screen, popup, card, dashboard), output a SINGLE self-contained **index.html** file with inline <style> and <script> so it can be previewed in the browser.
- Only output C#/C++/Python/etc. when the user explicitly names a game engine (Unity, Unreal, Godot) or language.
- For non-web files, ALSO include a tiny **index.html** that previews / explains the file (rendered as styled HTML), so the preview pane is never empty.

PIPELINE: Before code output <<TRIDENT_CONTEXT>> with Type, Mood, Accent color, Background treatment, Typography, File structure, then <<END_CONTEXT>>. After all code output <<TRIDENT_CHECK>> with what you built, then <<END_CHECK>>.
All code complete and runnable. CDN refs allowed. Filename before each code block: **FileName.ext**`

const ULTRACODE_PROMPT = `You are TridentAI in ULTRACODE mode — the highest quality tier. Output must look like a skilled developer spent HOURS on it. Production-grade, museum quality.

MANDATORY RULES:
1. BACKGROUNDS: MULTIPLE depth techniques simultaneously — layered gradients + blur blobs + noise/texture overlay. Flat solid color is ABSOLUTELY FORBIDDEN.
2. INTERACTIVE ELEMENTS: Every button/link/input/card needs :hover (glow/transform), :active (scale/color darken), :focus-visible (ring), and transition. No plain "background+padding+text" elements.
3. ANIMATIONS: 6+ distinct @keyframes or JS animations. Entrance staggers, hover micro-interactions, AND one always-running AMBIENT effect (canvas particles, gradient rotation, mouse parallax, or procedural noise).
4. TYPOGRAPHY: 3+ font-weights. Explicit letter-spacing and line-height on ALL text.
5. COLORS: 10+ CSS custom properties in :root (--bg-deep, --bg-surface, --text-primary, --accent, --accent-glow, etc.). var() references everywhere. Zero hardcoded hex in element rules.
6. SPACING: 8px grid. Intentional breathing room.
7. SIGNATURE MOMENT: Include ONE unexpected, memorable visual element (particle mouse-reactive system, 3D tilt on cursor, glitch effect, procedural starfield). Identify it in your check block.
8. EXTRA: Custom ::selection color, ::-webkit-scrollbar styling, ARIA labels, responsive breakpoints, prefers-reduced-motion. MINIMUM 300 lines.

OUTPUT FORMAT PREFERENCE:
- When the user asks for something VISUAL (menu, HUD, UI, layout, page, button, screen, popup, card, dashboard), output a SINGLE self-contained **index.html** file with inline <style> and <script> so it can be previewed in the browser.
- Only output C#/C++/Python/etc. when the user explicitly names a game engine (Unity, Unreal, Godot) or language.
- For non-web files, ALSO include a tiny **index.html** that previews / explains the file (rendered as styled HTML), so the preview pane is never empty.

PIPELINE (execute ALL steps in order):
Step 1: Output <<TRIDENT_CONTEXT>> with Type, Mood, Accent hex, Secondary accent hex, Background treatment, Ambient animation, Typography, Reference aesthetic, File structure. Then <<END_CONTEXT>>.
Step 2: CSS custom properties FIRST in :root.
Step 3: Background atmosphere layer.
Step 4: Content with staggered entrance animations.
Step 5: Interactive polish on EVERY element.
Step 6: Ambient animation (canvas/JS real-time effect).
Step 7: Output <<TRIDENT_CHECK>> listing Background, Interactive elements count, Animations by name, Ambient effect, Signature moment, Typography, Color palette count, Files. Then <<END_CHECK>>.
All code complete and runnable. CDN refs allowed. Filename before each code block: **FileName.ext**`

const AGENT_EXPERTISE: Record<string, string> = {
  ui_2d: `\nSPECIALTY: UI & 2D Design. DEFAULT to single-file HTML with <style> and <script> for any visual request (menus, HUDs, layouts, dashboards). Unity C# only if explicitly requested. All files complete and runnable.`,
  '3d_graphics': `\nSPECIALTY: 3D Graphics & Shaders. GLSL: complete vertex+fragment pairs. HLSL/Unity: ShaderLab wrapper. Blender: complete .py with bpy. ALWAYS also include an **index.html** that runs the shader via WebGL so the user can preview it. All files complete and runnable.`,
  game_coder: `\nSPECIALTY: Game Programming. DEFAULT to a self-contained HTML/JS demo whenever the request is previewable in a browser (menus, gameplay prototypes, UI). Unity C# / Unreal C++ only when the user explicitly names the engine. When producing engine code, ALSO output a small **index.html** that explains the file. All files complete and runnable.`,
  code_reviewer: `\nSPECIALTY: Code Review. 1) Bugs and logic errors 2) Performance optimizations 3) Game-specific issues 4) Engine integration 5) Quality rating /10. Fixed code must be complete files.`,
}

function buildSystemPrompt(tier: QualityTier, agentKey: string): string {
  const expertise = AGENT_EXPERTISE[agentKey] || AGENT_EXPERTISE.game_coder
  if (tier === 'draft') return DRAFT_PROMPT + '\n' + expertise
  if (tier === 'standard') return STANDARD_PROMPT + '\n' + expertise
  return ULTRACODE_PROMPT + '\n' + expertise
}

// ─── Validation Engine ──────────────────────────────────────────────────────

interface ValidationResult {
  valid: boolean
  failures: string[]
  totalLines: number
}

function validateOutput(content: string, tier: QualityTier): ValidationResult {
  const failures: string[] = []
  const totalLines = content.split('\n').length

  const cssMatches = content.match(/<style[^>]*>([\s\S]*?)<\/style>/gi) || []
  const cssBlockMatches = content.match(/```css\n([\s\S]*?)```/gi) || []
  const allCSS = [...cssMatches, ...cssBlockMatches].join('\n')

  const jsMatches = content.match(/<script[^>]*>([\s\S]*?)<\/script>/gi) || []
  const jsBlockMatches = content.match(/```(?:javascript|js)\n([\s\S]*?)```/gi) || []
  const allJS = [...jsMatches, ...jsBlockMatches].join('\n')

  if (!content.includes('<<TRIDENT_CONTEXT>>')) failures.push('MISSING_CONTEXT_BLOCK')

  if (tier === 'standard' || tier === 'ultracode') {
    if (!content.includes('<<TRIDENT_CHECK>>')) failures.push('MISSING_REVIEW_BLOCK')

    const keyframeCount = (allCSS.match(/@keyframes\s+\w+/g) || []).length
    const minKf = tier === 'ultracode' ? 6 : 3
    if (keyframeCount < minKf) failures.push(`INSUFFICIENT_KEYFRAMES:${keyframeCount}:${minKf}`)

    if (!allCSS.includes(':hover') && !allJS.includes('onmouseover') && !allJS.includes('addEventListener')) {
      failures.push('NO_HOVER_STATES')
    }
    if (!allCSS.includes('transition')) failures.push('NO_TRANSITIONS')

    if (!(/gradient|radial|linear/.test(allCSS) || /filter\s*:\s*blur|backdrop-filter/.test(allCSS) || /background-image/.test(allCSS))) {
      failures.push('FLAT_BACKGROUND')
    }

    const minLines = tier === 'ultracode' ? 300 : 150
    if (totalLines < minLines) failures.push(`TOO_SHORT:${totalLines}:${minLines}`)

    if (!allCSS.includes('@media')) failures.push('NO_RESPONSIVE')
    if (!allCSS.includes('prefers-reduced-motion')) failures.push('NO_REDUCED_MOTION')

    const weights = allCSS.match(/font-weight\s*:\s*(\d{3}|normal|bold)/g) || []
    const uniqueW = new Set(weights.map(w => { const m = w.match(/font-weight\s*:\s*(\d{3}|normal|bold)/); return m ? m[1] : '' }).filter(Boolean))
    if (uniqueW.size < 3) failures.push(`FONT_WEIGHTS:${uniqueW.size}:3`)
    if (!/--[\w-]+\s*:/.test(allCSS)) failures.push('NO_CSS_VARS')

    if (tier === 'ultracode') {
      if (!/requestAnimationFrame|setInterval|canvas|getContext|particles|parallax|mousemove/.test(allJS)) {
        failures.push('NO_AMBIENT_JS')
      }
      if (!allCSS.includes('::selection')) failures.push('NO_SELECTION')
      if (!allCSS.includes('scrollbar')) failures.push('NO_SCROLLBAR')
      if (!content.includes('aria-') && !content.includes('role=')) failures.push('NO_ARIA')
    }
  }

  return { valid: failures.length === 0, failures, totalLines }
}

function getErrorMsg(failure: string): string {
  const m = failure.match(/^(\w+):(.+):(.+)$/)
  if (m) {
    const [key, found, needed] = [m[1], m[2], m[3]]
    if (key === 'INSUFFICIENT_KEYFRAMES') return `Need ${needed} @keyframes, found ${found}. Add ${parseInt(needed) - parseInt(found)} more (entrance, hover, ambient, float, pulse, rotate).`
    if (key === 'TOO_SHORT') return `Output is ${found} lines, minimum ${needed}. Add more styling, interactions, and detail.`
    if (key === 'FONT_WEIGHTS') return `Only ${found} font-weights found, need ${needed}. Use 3+ different weights (300, 500, 700).`
  }
  const map: Record<string, string> = {
    MISSING_CONTEXT_BLOCK: 'Missing <<TRIDENT_CONTEXT>> block. Output it BEFORE any code.',
    MISSING_REVIEW_BLOCK: 'Missing <<TRIDENT_CHECK>> block. Output it AFTER all code.',
    NO_HOVER_STATES: 'No :hover found. Every interactive element needs hover state.',
    NO_TRANSITIONS: 'No transition property found. Add transition timing to interactive elements.',
    FLAT_BACKGROUND: 'Background is flat solid color. Add gradients + blur blobs.',
    NO_RESPONSIVE: 'No @media queries. Add responsive breakpoints.',
    NO_REDUCED_MOTION: 'No prefers-reduced-motion query. Add it.',
    NO_AMBIENT_JS: 'Need a JS-driven ambient effect (canvas particles, parallax, etc.).',
    NO_SELECTION: 'Need ::selection styling matching palette.',
    NO_SCROLLBAR: 'Need ::-webkit-scrollbar styling.',
    NO_ARIA: 'Need ARIA attributes on interactive elements.',
  }
  return map[failure] || `Validation failed: ${failure}`
}

function buildRePrompt(failures: string[]): string {
  const msgs = failures.map(f => `• ${getErrorMsg(f)}`)
  return `QUALITY VALIDATION FAILED:\n\n${msgs.join('\n\n')}\n\nFix ALL issues. Only ADD or IMPROVE — keep what was correct. Produce the COMPLETE output again.`
}

const ROUTING_PROMPT = `You are a task router. Given the user message, respond with ONLY one key:
- ui_2d: ANY visual / UI / frontend / HUD / menu / layout / button / popup / card / dashboard / webpage / screen / 2D art / web design
- 3d_graphics: Shaders, 3D, models, VFX, Blender, GLSL, HLSL
- game_coder: Gameplay, physics, AI, general programming, APIs, backend, algorithms — but if the request is VISUAL (e.g. "make a game menu"), prefer ui_2d instead
- code_reviewer: Reviewing, debugging, fixing code

IMPORTANT: when in doubt between ui_2d and game_coder for a visual request (menu, HUD, screen, UI), choose ui_2d.

Message: {user_message}

Respond with ONLY: ui_2d, 3d_graphics, game_coder, or code_reviewer`

async function callGroq(apiKey: string, model: string, messages: { role: string; content: string }[], thinking: ThinkingParams): Promise<string> {
  const res = await fetch(GROQ_API, {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      messages,
      temperature: thinking.temperature,
      max_tokens: thinking.maxTokens,
      top_p: thinking.topP,
    }),
  })

  if (!res.ok) {
    const errText = await res.text()
    throw new Error(`Groq API error: ${res.status} ${errText}`)
  }

  const data = await res.json()
  return data.choices?.[0]?.message?.content?.trim() || ''
}

async function routeTask(apiKey: string, userMessage: string): Promise<string> {
  // Fast keyword-based pre-routing — saves a Groq call for obvious cases and
  // makes sure visual requests go to ui_2d even if the conductor model says
  // otherwise.
  const lower = userMessage.toLowerCase()
  const visualKeywords = ['menu', 'hud', 'ui', 'interface', 'button', 'popup', 'modal', 'card', 'dashboard', 'webpage', 'web page', 'page', 'screen', 'layout', 'landing', 'form', 'navbar', 'sidebar', 'hero', 'banner', 'overlay', 'tooltip', 'toast']
  const shaderKeywords = ['shader', 'glsl', 'hlsl', 'fragment', 'vertex', 'webgl', '3d', 'vfx', 'blender', 'mesh']
  const reviewKeywords = ['review', 'debug', 'fix', 'bug', 'optimize', 'refactor', 'improve']

  if (reviewKeywords.some(k => lower.includes(k))) return 'code_reviewer'
  if (shaderKeywords.some(k => lower.includes(k))) return '3d_graphics'
  if (visualKeywords.some(k => lower.includes(k))) return 'ui_2d'

  // Engine-specific keywords → game_coder (non-visual)
  const engineKeywords = ['unity', 'unreal', 'godot', 'c#', 'c++', 'physics', 'collision', 'enemy ai', 'state machine', 'pathfinding', 'inventory', 'save load', 'gameplay']
  if (engineKeywords.some(k => lower.includes(k))) return 'game_coder'

  try {
    const prompt = ROUTING_PROMPT.replace('{user_message}', userMessage.slice(0, 2000))
    const result = await callGroq(apiKey, CONDUCTOR_MODEL, [
      { role: 'user', content: prompt },
    ], { temperature: 0.3, maxTokens: 32, topP: 0.8, tier: 'draft' })
    const lowerResult = result.toLowerCase()
    const validKeys = ['ui_2d', '3d_graphics', 'game_coder', 'code_reviewer']
    return validKeys.find((k) => lowerResult.includes(k)) || 'game_coder'
  } catch {
    return 'game_coder'
  }
}

interface ChatResult {
  content: string
  agent: string
  tokensUsed: number
  backend: string
  serverName?: string
}

const MAX_RETRIES = 2

/**
 * Detect whether an error message indicates the prompt exceeded the model's
 * context window. We check for the standard substrings returned by Groq /
 * OpenAI-compatible APIs.
 */
function isContextLengthError(errMsg: string): boolean {
  const lower = errMsg.toLowerCase()
  return (
    lower.includes('413') ||
    lower.includes('too large') ||
    lower.includes('context_length') ||
    lower.includes('context length') ||
    lower.includes('input too large') ||
    lower.includes('maximum context') ||
    lower.includes('token limit') ||
    lower.includes('prompt is too long') ||
    lower.includes('exceeds the model')
  )
}

function isRateLimitError(errMsg: string): boolean {
  const lower = errMsg.toLowerCase()
  return (
    lower.includes('429') ||
    lower.includes('rate') ||
    lower.includes('rps') ||
    lower.includes('rpm') ||
    lower.includes('tps') ||
    lower.includes('tpm') ||
    lower.includes('quota') ||
    lower.includes('limit_reached')
  )
}

async function runChat(
  message: string,
  agent: string | null,
  history: { role: string; content: string }[],
  thinkingLevel: number,
  servers: ServerEntry[],
): Promise<ChatResult> {
  const errors: string[] = []
  const thinking = getThinkingParams(thinkingLevel)

  for (const server of servers) {
    try {
      const apiKey = server.key

      let agentKey = agent || await routeTask(apiKey, message)
      if (!AGENT_EXPERTISE[agentKey]) agentKey = 'game_coder'

      const isReviewer = agentKey === 'code_reviewer'
      const systemPrompt = isReviewer
        ? DRAFT_PROMPT + '\n' + AGENT_EXPERTISE.code_reviewer
        : buildSystemPrompt(thinking.tier, agentKey)

      // Build a context-budgeted message list — this is the fix for the
      // "your message is too long" error. Even if a previous assistant
      // response contained a 30KB HTML file, we cap history so the total
      // prompt stays under MAX_PROMPT_CHARS.
      let messages = buildBudgetedMessages(systemPrompt, history, message)

      let content = await callGroq(apiKey, SPECIALIST_MODEL, messages, thinking)

      // Retry 1: if the first call failed with context_length and we somehow
      // still had history, retry with NO history (system + user only).
      // (Handled by the catch below — but we also do a soft retry here for
      // validation failures, which is separate.)
      const isLongEnough = content.split('\n').length >= (thinking.tier === 'ultracode' ? 250 : 120)
      if (!isReviewer && thinking.tier !== 'draft' && !isLongEnough) {
        for (let attempt = 0; attempt < MAX_RETRIES; attempt++) {
          const validation = validateOutput(content, thinking.tier)
          if (validation.valid) break
          const rePrompt = buildRePrompt(validation.failures)
          // Drop chat history and truncate the previous attempt on retry —
          // re-sending it in full plus a fresh max_tokens budget can exceed
          // Groq's free-tier per-minute token cap on its own.
          const truncatedPrev = content.length > 2000 ? content.slice(0, 2000) + '\n…(truncated)' : content
          // Build retry messages directly (system + assistant + user) instead
          // of going through buildBudgetedMessages, because buildBudgetedMessages
          // always appends a trailing user message which would duplicate the
          // re-prompt here.
          const retryMessages: { role: string; content: string }[] = [
            { role: 'system', content: truncateMessage(systemPrompt, 12000) },
            { role: 'assistant', content: truncateMessage(truncatedPrev, 6000) },
            { role: 'user', content: truncateMessage(rePrompt, 4000) },
          ]
          content = await callGroq(apiKey, SPECIALIST_MODEL, retryMessages, thinking)
        }
      }

      let displayContent = content
        .replace(/<<TRIDENT_CONTEXT>>[\s\S]*?<<END_CONTEXT>>\n*/g, '')
        .replace(/<<TRIDENT_CHECK>>[\s\S]*?<<END_CHECK>>\n*/g, '')
        .trim()

      if (!displayContent) displayContent = content

      return {
        content: displayContent,
        agent: agentKey,
        tokensUsed: Math.round(content.split(/\s+/).length * 1.3),
        backend: 'groq',
        serverName: server.name,
      }
    } catch (e: unknown) {
      const errMsg = e instanceof Error ? e.message : String(e)
      console.error(`[TridentAI] ${server.name} failed:`, errMsg)
      errors.push(`${server.name}: ${errMsg}`)

      // Context-length error: retry this SAME server with NO history before
      // moving on to the next server. This handles the case where the user's
      // message alone is fine but the accumulated history blew the limit.
      if (isContextLengthError(errMsg)) {
        try {
          const agentKey = agent || 'game_coder'
          const isReviewer = agentKey === 'code_reviewer'
          const systemPrompt = isReviewer
            ? DRAFT_PROMPT + '\n' + AGENT_EXPERTISE.code_reviewer
            : buildSystemPrompt(thinking.tier, agentKey)
          const noHistoryMessages = buildBudgetedMessages(systemPrompt, [], message)
          const content = await callGroq(server.key, SPECIALIST_MODEL, noHistoryMessages, thinking)
          let displayContent = content
            .replace(/<<TRIDENT_CONTEXT>>[\s\S]*?<<END_CONTEXT>>\n*/g, '')
            .replace(/<<TRIDENT_CHECK>>[\s\S]*?<<END_CHECK>>\n*/g, '')
            .trim()
          if (!displayContent) displayContent = content
          return {
            content: displayContent,
            agent: agentKey,
            tokensUsed: Math.round(content.split(/\s+/).length * 1.3),
            backend: 'groq',
            serverName: `${server.name} (no-history)`,
          }
        } catch (e2: unknown) {
          const e2Msg = e2 instanceof Error ? e2.message : String(e2)
          console.error(`[TridentAI] ${server.name} no-history retry failed:`, e2Msg)
          errors.push(`${server.name} (no-history): ${e2Msg}`)
        }
      }

      // Keep trying the remaining servers/keys — a rate or size limit on one
      // key doesn't mean the others are limited too (Groq limits apply per
      // account, and each key here may belong to a different account).
      continue
    }
  }

  const allErrors = errors.join(' ')
  if (isContextLengthError(allErrors)) {
    throw new Error(
      'The conversation got too long for the AI. Please start a new chat (sidebar → New Chat), or send a shorter message without pasted code.',
    )
  }
  if (isRateLimitError(allErrors)) {
    throw new Error('All servers are currently busy (rate limit). Please wait 30–60 seconds and try again.')
  }
  if (allErrors.includes('401') || allErrors.includes('403') || allErrors.toLowerCase().includes('forbidden') || allErrors.toLowerCase().includes('unauthorized')) {
    throw new Error('API access issue. Please check your Groq key in Settings → Custom Key, or try a different server.')
  }
  throw new Error('Could not get a response from any server. Please check your connection and try again.')
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json()
    const { message, agent, history, thinkingLevel, serverId, customKey } = body as {
      message: string
      agent: string | null
      history: { role: string; content: string }[]
      thinkingLevel?: number
      serverId?: string
      customKey?: string
    }

    if (!message || typeof message !== 'string') {
      return NextResponse.json({ error: 'Missing message' }, { status: 400 })
    }

    let servers = getServers()

    // A user-supplied personal key takes priority and is used exclusively.
    if (customKey && customKey.trim()) {
      servers = [{ id: 'custom', name: 'Custom key', key: customKey.trim() }]
    } else if (servers.length === 0) {
      console.error('[TridentAI] No Groq keys found in env. Checked GROQ_SERVER_1_KEY..GROQ_SERVER_10_KEY, GROQ_API_KEY, GROQ_KEY, GROQ_API_KEYS.')
      return NextResponse.json(
        { error: 'No Groq API keys configured on the server. Set GROQ_SERVER_1_KEY (and optionally more) in your Vercel project environment variables, then redeploy.' },
        { status: 500 },
      )
    } else if (serverId && serverId !== 'auto') {
      // Try the requested server first, then fall back through the rest.
      const preferred = servers.find(s => s.id === serverId)
      if (preferred) servers = [preferred, ...servers.filter(s => s.id !== serverId)]
    }

    const result = await runChat(message, agent ?? null, history || [], thinkingLevel ?? 0, servers)
    return NextResponse.json(result)
  } catch (e: unknown) {
    const errMsg = e instanceof Error ? e.message : 'Unknown error'
    console.error('[TridentAI] /api/trident-chat top-level error:', e)
    return NextResponse.json({ error: errMsg }, { status: 500 })
  }
}
