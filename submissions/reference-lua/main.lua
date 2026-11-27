-- Causal PC-SNN in plain Lua: a second reference, next to the NumPy one.
--
--   luajit main.lua check CHECK_TXT CHECK_OUT_TXT
--   luajit main.lua run INPUTS_TXT RESULT_TXT
--
-- Same model, formulas and names as causal_pc.py and docs/causal_pc_math.md.
-- Both commands use the same functions, as the rules require. Arrays are
-- flat Lua tables in row-major order, so element (k, i) of an n x m array is
-- a[k * m + i + 1] with 0-based k and i. Weights are (pre, post) like the
-- inputs; spikes are 0.0 or 1.0.

local THRESHOLD = 1.0           -- every IF neuron fires at voltage >= 1
local STEPS = 32                -- time steps per sample
local ALPHA = 1 - math.exp(-0.5)  -- error/eligibility low-pass, time constant 2 steps
local INPUT_GAIN = 0.5          -- input neurons receive 0.5 * pixel per step
local TEACHER_EVERY = 4         -- the correct class spikes at t = 3, 7, ..., 31
local FEEDBACK_GAIN = 8.0
local FEEDBACK_LEAK = 0.25      -- feedback also pulls the representation toward the prediction
local FEEDBACK_CLIP = 0.5       -- feedback charge is limited to [-0.5, 0.5]
local LEARNING_RATE = 1.0
local BATCH_SIZE = 64

local function zeros(count)
  local a = {}
  for i = 1, count do a[i] = 0.0 end
  return a
end

-- Plain-text arrays: a header line "name dim1 dim2 ..." (just "name" for a
-- scalar), then the values. Each array comes back as {shape = {...}, values...}.
local function load_text(path)
  local arrays, current, count = {}, nil, 0
  for line in io.lines(path) do
    local name = line:match("^%s*([%a_][%w_]*)")
    if name then
      local shape = {}
      for dim in line:gmatch("%s(%d+)") do shape[#shape + 1] = tonumber(dim) end
      current, count = {shape = shape}, 0
      arrays[name] = current
    elseif current then
      for value in line:gmatch("%S+") do
        count = count + 1
        current[count] = tonumber(value)
      end
    end
  end
  return arrays
end

-- arrays: a list of {name, shape, values}; integer = true writes whole numbers.
local function save_text(path, arrays)
  local out = assert(io.open(path, "w"))
  for _, array in ipairs(arrays) do
    local name, shape, values = array[1], array[2], array[3]
    out:write(name, #shape > 0 and " " .. table.concat(shape, " ") or "", "\n")
    local width = shape[#shape] or 1
    local format = array.integer and "%d" or "%.17g"  -- %.17g reads back to the same double
    for i = 1, #values do
      out:write(string.format(format, values[i]), i % width == 0 and "\n" or " ")
    end
  end
  out:close()
end

local function surrogate_slope(u)
  -- Stand-in for d(spike)/d(voltage) at the pre-reset voltage u.
  local d = 1.0 + math.abs(u - THRESHOLD) / 0.5
  return 0.5 / (d * d)
end

-- Non-leaky IF neurons with soft reset: add charge, fire where the voltage
-- reaches the threshold, subtract it. Writes the pre-reset voltage into u
-- and the spikes into spikes.
local function if_step(voltage, charge, u, spikes, count)
  for i = 1, count do
    local v = voltage[i] + charge[i]
    u[i] = v
    if v >= THRESHOLD then
      spikes[i] = 1.0
      voltage[i] = v - THRESHOLD
    else
      spikes[i] = 0.0
      voltage[i] = v
    end
  end
end

-- out (n x n_out) = spikes (n x n_in) @ weight + bias. Spikes are 0 or 1, so
-- the product just adds the rows of the neurons that fired.
local function weighted_sum(spikes, weight, bias, out, n, n_in, n_out)
  for k = 0, n - 1 do
    local o = k * n_out
    for j = 1, n_out do out[o + j] = 0.0 end
    for i = 0, n_in - 1 do
      if spikes[k * n_in + i + 1] ~= 0 then
        local row = i * n_out
        for j = 1, n_out do out[o + j] = out[o + j] + weight[row + j] end
      end
    end
    for j = 1, n_out do out[o + j] = out[o + j] + bias[j] end
  end
end

-- How each weight of one layer moves that layer's predicted-spike trace.
-- The bias counts as one more input that is always 1, so a synapse array is
-- n x (n_in + 1) x n_out and the gradient (n_in + 1) x n_out; the last row
-- belongs to the bias.
local function new_eligibility(n, n_in, n_out)
  local size = n * (n_in + 1) * n_out
  return {n = n, n_in = n_in, n_out = n_out,
          voltage = zeros(size),                    -- d(voltage)/d(weight), carried over steps
          trace = zeros(size),                      -- d(predicted trace)/d(weight)
          gradient = zeros((n_in + 1) * n_out)}     -- running sum of -error * trace
end

-- One step for every synapse: pre is n x n_in, slope and error are n x n_out.
local function eligibility_update(e, pre, slope, err)
  local n_in, n_out = e.n_in, e.n_out
  local voltage, trace, gradient = e.voltage, e.trace, e.gradient
  for k = 0, e.n - 1 do
    local post = k * n_out
    for i = 0, n_in do
      local a = i < n_in and pre[k * n_in + i + 1] or 1.0  -- the bias input is always 1
      local s = (k * (n_in + 1) + i) * n_out
      local row = i * n_out
      for j = 1, n_out do
        local v = voltage[s + j] + a                -- this step's charge adds the input spike
        local spike = v * slope[post + j]           -- chain rule through the surrogate
        voltage[s + j] = v - THRESHOLD * spike      -- a spike subtracts the threshold
        local tr = trace[s + j] + ALPHA * (spike - trace[s + j])  -- same low-pass as the error
        trace[s + j] = tr
        gradient[row + j] = gradient[row + j] - err[post + j] * tr
      end
    end
  end
end

local function model_from(arrays)
  local w0, w1 = arrays.weight_0, arrays.weight_1
  local model = {n_in = w0.shape[1], n_hidden = w0.shape[2], n_out = w1.shape[2]}
  for _, key in ipairs({"weight_0", "bias_0", "weight_1", "bias_1"}) do
    local copy = {}
    for i, v in ipairs(arrays[key]) do copy[i] = v end
    model[key] = copy
  end
  return model
end

-- Run one batch of n samples through time. Returns the PC energy and the
-- two layers' gradient sums (not yet divided by n * STEPS).
local function loss_and_gradients(model, x, target, n)
  local ni, nh, no = model.n_in, model.n_hidden, model.n_out
  local w0, b0, w1, b1 = model.weight_0, model.bias_0, model.weight_1, model.bias_1
  local input_charge = {}
  for i = 1, n * ni do input_charge[i] = INPUT_GAIN * x[i] end
  local v_in, u_in, inputs = zeros(n * ni), zeros(n * ni), zeros(n * ni)
  local v_pred, u_pred, predicted = zeros(n * nh), zeros(n * nh), zeros(n * nh)
  local v_rep, u_rep, hidden_spikes = zeros(n * nh), zeros(n * nh), zeros(n * nh)
  local v_out, u_out, output_spikes = zeros(n * no), zeros(n * no), zeros(n * no)
  local hidden_charge, rep_charge, out_charge = zeros(n * nh), zeros(n * nh), zeros(n * no)
  local hidden_error, output_error = zeros(n * nh), zeros(n * no)
  local hidden_slope, output_slope = zeros(n * nh), zeros(n * no)
  local feedback, sent = zeros(n * nh), zeros(n * no)
  local eligibility = {new_eligibility(n, ni, nh), new_eligibility(n, nh, no)}
  local energy = 0.0

  for t = 0, STEPS - 1 do
    if_step(v_in, input_charge, u_in, inputs, n * ni)
    weighted_sum(inputs, w0, b0, hidden_charge, n, ni, nh)
    if_step(v_pred, hidden_charge, u_pred, predicted, n * nh)
    for i = 1, n * nh do rep_charge[i] = hidden_charge[i] + feedback[i] end
    if_step(v_rep, rep_charge, u_rep, hidden_spikes, n * nh)
    weighted_sum(hidden_spikes, w1, b1, out_charge, n, nh, no)
    if_step(v_out, out_charge, u_out, output_spikes, n * no)
    local teaching = t % TEACHER_EVERY == TEACHER_EVERY - 1

    local squares = 0.0
    for i = 1, n * nh do
      local e = hidden_error[i]
      e = e + ALPHA * (hidden_spikes[i] - predicted[i] - e)
      hidden_error[i] = e
      squares = squares + e * e
      hidden_slope[i] = surrogate_slope(u_pred[i])
    end
    for i = 1, n * no do
      local teacher = teaching and target[i] or 0.0
      local e = output_error[i]
      e = e + ALPHA * (teacher - output_spikes[i] - e)
      output_error[i] = e
      squares = squares + e * e
      output_slope[i] = surrogate_slope(u_out[i])
      sent[i] = e * output_slope[i]
    end
    energy = energy + 0.5 * squares

    eligibility_update(eligibility[1], inputs, hidden_slope, hidden_error)
    eligibility_update(eligibility[2], hidden_spikes, output_slope, output_error)

    -- Feedback for the next step only, through the current W1^T; learning
    -- treats it as given.
    for k = 0, n - 1 do
      for j = 0, nh - 1 do
        local message = 0.0
        for o = 1, no do message = message + sent[k * no + o] * w1[j * no + o] end
        local h = k * nh + j + 1
        local f = FEEDBACK_GAIN * message - FEEDBACK_LEAK * hidden_error[h]
        feedback[h] = math.min(math.max(f, -FEEDBACK_CLIP), FEEDBACK_CLIP)
      end
    end
  end
  return energy / (n * STEPS), eligibility[1].gradient, eligibility[2].gradient
end

-- SGD on one layer: weight and bias minus lr * gradient / (n * STEPS).
local function sgd_step(weight, bias, gradient, n_in, n_out, scale)
  for i = 1, n_in * n_out do
    weight[i] = weight[i] - LEARNING_RATE * (gradient[i] / scale)
  end
  for j = 1, n_out do
    bias[j] = bias[j] - LEARNING_RATE * (gradient[n_in * n_out + j] / scale)
  end
end

local function train_batch(model, x, target, n)
  local energy, g0, g1 = loss_and_gradients(model, x, target, n)
  local scale = n * STEPS
  sgd_step(model.weight_0, model.bias_0, g0, model.n_in, model.n_hidden, scale)
  sgd_step(model.weight_1, model.bias_1, g1, model.n_hidden, model.n_out, scale)
  return energy
end

-- Free inference: no teacher, no feedback. Output spike counts over 32 steps.
local function spike_counts(model, x, n)
  local ni, nh, no = model.n_in, model.n_hidden, model.n_out
  local input_charge = {}
  for i = 1, n * ni do input_charge[i] = INPUT_GAIN * x[i] end
  local v_in, u_in, inputs = zeros(n * ni), zeros(n * ni), zeros(n * ni)
  local v_hid, u_hid, hidden = zeros(n * nh), zeros(n * nh), zeros(n * nh)
  local v_out, u_out, outputs = zeros(n * no), zeros(n * no), zeros(n * no)
  local hidden_charge, out_charge, counts = zeros(n * nh), zeros(n * no), zeros(n * no)
  for _ = 1, STEPS do
    if_step(v_in, input_charge, u_in, inputs, n * ni)
    weighted_sum(inputs, model.weight_0, model.bias_0, hidden_charge, n, ni, nh)
    if_step(v_hid, hidden_charge, u_hid, hidden, n * nh)
    weighted_sum(hidden, model.weight_1, model.bias_1, out_charge, n, nh, no)
    if_step(v_out, out_charge, u_out, outputs, n * no)
    for i = 1, n * no do counts[i] = counts[i] + outputs[i] end
  end
  return counts
end

-- Class with the most output spikes; ties (and silence) go to the smallest index.
local function predict(model, x, n)
  local counts, no, classes = spike_counts(model, x, n), model.n_out, {}
  for k = 0, n - 1 do
    local best = 0
    for o = 1, no - 1 do
      if counts[k * no + o + 1] > counts[k * no + best + 1] then best = o end
    end
    classes[k + 1] = best
  end
  return classes
end

local function one_hot(labels, n_out)
  local target = zeros(#labels * n_out)
  for k = 0, #labels - 1 do target[k * n_out + labels[k + 1] + 1] = 1.0 end
  return target
end

local function parameters(model, prefix)
  return {
    {prefix .. "weight_0", {model.n_in, model.n_hidden}, model.weight_0},
    {prefix .. "bias_0", {model.n_hidden}, model.bias_0},
    {prefix .. "weight_1", {model.n_hidden, model.n_out}, model.weight_1},
    {prefix .. "bias_1", {model.n_out}, model.bias_1},
  }
end

local function check(source, output)
  local case = load_text(source)

  -- Four steps of one IF pair and one eligibility trace, from zero state.
  local steps, width = case.charge.shape[1], case.charge.shape[2]
  local voltage, u, fired = zeros(width), zeros(width), zeros(width)
  local trace = new_eligibility(1, width, width)
  local spikes, voltages, eligibilities = {}, {}, {}
  for t = 0, steps - 1 do
    local charge, pre, err, slope = {}, {}, {}, {}
    for j = 1, width do
      charge[j] = case.charge[t * width + j]
      pre[j] = case.pre[t * width + j]
      err[j] = case.error[t * width + j]
    end
    if_step(voltage, charge, u, fired, width)
    for j = 1, width do slope[j] = surrogate_slope(u[j]) end
    eligibility_update(trace, pre, slope, err)
    for j = 1, width do
      spikes[#spikes + 1] = fired[j]
      voltages[#voltages + 1] = voltage[j]
    end
    for _, v in ipairs(trace.trace) do eligibilities[#eligibilities + 1] = v end
  end

  -- One SGD step of the small network on three samples, then free inference.
  local model = model_from(case)
  local n = #case.small_y
  local energy = train_batch(model, case.small_x, one_hot(case.small_y, model.n_out), n)
  local counts = spike_counts(model, case.small_x, n)

  local answers = {
    {"spikes", {steps, width}, spikes, integer = true},
    {"voltage", {steps, width}, voltages},
    {"eligibility", {steps, width + 1, width}, eligibilities},
    {"gradient_sum", {width + 1, width}, trace.gradient},
    {"small_energy", {}, {energy}},
    {"small_counts", {n, model.n_out}, counts, integer = true},
  }
  for _, array in ipairs(parameters(model, "updated_")) do answers[#answers + 1] = array end
  save_text(output, answers)
end

local function run(source, output)
  local data = load_text(source)
  local model = model_from(data)
  local ni, no = model.n_in, model.n_out
  local x_train, y_train, order = data.x_train, data.y_train, data.epoch_order
  local epochs, count = order.shape[1], order.shape[2]
  local x, target = {}, {}
  for epoch = 0, epochs - 1 do        -- 100 epochs, 17 batches each
    for start = 0, count - 1, BATCH_SIZE do
      local n = math.min(BATCH_SIZE, count - start)
      for k = 0, n - 1 do
        local row = order[epoch * count + start + k + 1]
        for i = 1, ni do x[k * ni + i] = x_train[row * ni + i] end
        for o = 1, no do target[k * no + o] = 0.0 end
        target[k * no + y_train[row + 1] + 1] = 1.0
      end
      train_batch(model, x, target, n)
    end
  end
  local result = parameters(model, "")
  local n_val = data.x_val.shape[1]
  result[#result + 1] = {"predictions", {n_val}, predict(model, data.x_val, n_val), integer = true}
  save_text(output, result)
end

local command, source, output = ...
local commands = {check = check, run = run}
if not commands[command] or not source or not output then
  io.stderr:write("usage: luajit main.lua check|run SOURCE_TXT OUTPUT_TXT\n")
  os.exit(2)
end
commands[command](source, output)
