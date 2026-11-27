-- Point links between the docs that also have HTML versions at the .html files.
-- Other links (contest.md, source files) and links to this document's own
-- Markdown source stay as they are.
local has_html = { ["causal_pc_math"] = true, ["tutorial.zh"] = true, ["tutorial.en"] = true }
local input = PANDOC_STATE.input_files[1] or ""
local self = input:match("([%w_%.]+)%.md$")

-- The docs write math the way GitHub needs it, so GitHub's Markdown pass
-- cannot touch it: $`...`$ inline and ```math blocks. Pandoc reads the first
-- as math wrapped in backticks and the second as a code block; turn both
-- back into plain TeX math.
function Math(el)
  el.text = el.text:match("^`(.*)`$") or el.text
  return el
end

function CodeBlock(el)
  if el.classes:includes("math") then
    return pandoc.Para({ pandoc.Math("DisplayMath", "\n" .. el.text .. "\n") })
  end
end

function Link(el)
  local name, anchor = el.target:match("^([%w_%.]+)%.md(#?.*)$")
  if name and has_html[name] and name ~= self then
    el.target = name .. ".html" .. anchor
  end
  return el
end
