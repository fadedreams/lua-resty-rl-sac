-- Soft Actor-Critic in pure Lua. Actions are continuous, each in [-1, 1].
local exp, log, sqrt, random = math.exp, math.log, math.sqrt, math.random
local cos, pi, max, min = math.cos, math.pi, math.max, math.min

local _M = { _VERSION = "0.1.0" }
local mt = { __index = _M }

local function randn()
    return sqrt(-2 * log(1 - random())) * cos(2 * pi * random())
end

-- A network is a list of layers; layer weights include the bias at the end.
local function new_net(sizes)
    local net = { t = 0 }
    for l = 1, #sizes - 1 do
        local ni, no = sizes[l], sizes[l + 1]
        local L = { ni = ni, no = no, w = {}, g = {}, m = {}, v = {} }
        for k = 1, no * (ni + 1) do
            L.w[k] = (random() * 2 - 1) / sqrt(ni)
            L.g[k], L.m[k], L.v[k] = 0, 0, 0
        end
        net[l] = L
    end
    return net
end

local function forward(net, x)
    local acts = { x }
    for l, L in ipairs(net) do
        local y, ni, w = {}, L.ni, L.w
        for o = 1, L.no do
            local base = (o - 1) * (ni + 1)
            local s = w[base + ni + 1]
            for i = 1, ni do s = s + w[base + i] * x[i] end
            if l < #net and s < 0 then s = 0 end      -- ReLU on hidden layers
            y[o] = s
        end
        x = y
        acts[l + 1] = y
    end
    return x, acts
end

-- Returns d(loss)/d(input). Adds to weight gradients only if `learn`.
local function backward(net, acts, dy, learn)
    for l = #net, 1, -1 do
        local L, x, y = net[l], acts[l], acts[l + 1]
        local ni, w, g, dx = L.ni, L.w, L.g, {}
        for i = 1, ni do dx[i] = 0 end
        for o = 1, L.no do
            local d = dy[o]
            if l < #net and y[o] <= 0 then d = 0 end
            local base = (o - 1) * (ni + 1)
            for i = 1, ni do
                dx[i] = dx[i] + d * w[base + i]
                if learn then g[base + i] = g[base + i] + d * x[i] end
            end
            if learn then g[base + ni + 1] = g[base + ni + 1] + d end
        end
        dy = dx
    end
    return dy
end

local function adam(net, lr, batch)
    net.t = net.t + 1
    local c1, c2 = 1 - 0.9 ^ net.t, 1 - 0.999 ^ net.t
    for _, L in ipairs(net) do
        local w, g, m, v = L.w, L.g, L.m, L.v
        for k = 1, #w do
            local d = g[k] / batch
            m[k] = 0.9 * m[k] + 0.1 * d
            v[k] = 0.999 * v[k] + 0.001 * d * d
            w[k] = w[k] - lr * (m[k] / c1) / (sqrt(v[k] / c2) + 1e-8)
            g[k] = 0
        end
    end
end

local function blend(target, source, tau)
    for l, L in ipairs(target) do
        for k = 1, #L.w do
            L.w[k] = (1 - tau) * L.w[k] + tau * source[l].w[k]
        end
    end
end

local function concat(a, b)
    local out = {}
    for i = 1, #a do out[i] = a[i] end
    for i = 1, #b do out[#a + i] = b[i] end
    return out
end

function _M.new(o)
    assert(o and o.state_dim and o.action_dim, "state_dim and action_dim required")
    local h, n = o.hidden or 32, o.action_dim
    local critic = { o.state_dim + n, h, h, 1 }
    local self = setmetatable({
        n = n,
        gamma = o.gamma or 0.99,
        tau = o.tau or 0.005,
        lr = o.lr or 3e-3,
        batch = o.batch or 32,
        capacity = o.capacity or 10000,
        log_alpha = log(o.alpha or 0.2),
        alpha_t = 0, alpha_m = 0, alpha_v = 0,
        buffer = {}, pos = 0,
        actor = new_net({ o.state_dim, h, h, 2 * n }),
        q1 = new_net(critic), q2 = new_net(critic),
        t1 = new_net(critic), t2 = new_net(critic),
    }, mt)
    blend(self.t1, self.q1, 1)
    blend(self.t2, self.q2, 1)
    return self
end

-- Sample a squashed Gaussian action and its log probability.
local function sample(self, state, deterministic)
    local out, acts = forward(self.actor, state)
    local a, c, logp = {}, { acts = acts, eps = {}, std = {}, free = {} }, 0
    for i = 1, self.n do
        local raw = out[self.n + i]
        local ls = max(-5, min(2, raw))
        local std, eps = exp(ls), deterministic and 0 or randn()
        local u = out[i] + std * eps
        a[i] = 2 / (1 + exp(-2 * u)) - 1                -- tanh(u)
        logp = logp - 0.5 * eps * eps - ls - 0.5 * log(2 * pi)
                    - log(1 - a[i] * a[i] + 1e-6)
        c.eps[i], c.std[i], c.free[i] = eps, std, raw > -5 and raw < 2
    end
    return a, logp, c
end

function _M.act(self, state, deterministic)
    return (sample(self, state, deterministic))
end

function _M.remember(self, state, action, reward, next_state, done)
    self.pos = self.pos % self.capacity + 1
    self.buffer[self.pos] = { state, action, reward, next_state, done }
end

-- One gradient step. Returns false until there is a full batch of data.
function _M.train(self)
    local size, B, n = #self.buffer, self.batch, self.n
    if size < B then return false end
    local alpha, batch = exp(self.log_alpha), {}

    -- critics: move towards reward + discounted soft value of the next state
    for b = 1, B do
        local t = self.buffer[random(size)]
        batch[b] = t
        local y = t[3]
        if not t[5] then
            local a2, logp2 = sample(self, t[4])
            local x2 = concat(t[4], a2)
            local v = min(forward(self.t1, x2)[1], forward(self.t2, x2)[1])
            y = y + self.gamma * (v - alpha * logp2)
        end
        local x = concat(t[1], t[2])
        for _, q in ipairs({ self.q1, self.q2 }) do
            local out, acts = forward(q, x)
            backward(q, acts, { out[1] - y }, true)
        end
    end
    adam(self.q1, self.lr, B)
    adam(self.q2, self.lr, B)

    -- actor: maximise min(Q) + alpha * entropy
    local logp_sum = 0
    for b = 1, B do
        local s = batch[b][1]
        local a, logp, c = sample(self, s)
        logp_sum = logp_sum + logp
        local x = concat(s, a)
        local v1, c1 = forward(self.q1, x)
        local v2, c2 = forward(self.q2, x)
        local q, qc = self.q1, c1
        if v2[1] < v1[1] then q, qc = self.q2, c2 end
        local dx = backward(q, qc, { 1 }, false)        -- dQ/d(input)
        local dout = {}
        for i = 1, n do
            local sq = 1 - a[i] * a[i]
            local dlogp = 2 * a[i] * sq / (sq + 1e-6)
            local dq = dx[#s + i] * sq
            local k = c.std[i] * c.eps[i]
            dout[i] = alpha * dlogp - dq
            dout[n + i] = c.free[i] and (alpha * (dlogp * k - 1) - dq * k) or 0
        end
        backward(self.actor, c.acts, dout, true)
    end
    adam(self.actor, self.lr, B)

    -- temperature: keep entropy near the target of -action_dim
    local g = -(logp_sum / B - n)
    self.alpha_t = self.alpha_t + 1
    self.alpha_m = 0.9 * self.alpha_m + 0.1 * g
    self.alpha_v = 0.999 * self.alpha_v + 0.001 * g * g
    self.log_alpha = self.log_alpha - self.lr
        * (self.alpha_m / (1 - 0.9 ^ self.alpha_t))
        / (sqrt(self.alpha_v / (1 - 0.999 ^ self.alpha_t)) + 1e-8)

    blend(self.t1, self.q1, self.tau)
    blend(self.t2, self.q2, self.tau)
    return true
end

local NETS = { "actor", "q1", "q2", "t1", "t2" }
local SCALARS = { "log_alpha", "alpha_t", "alpha_m", "alpha_v" }

-- Everything needed to continue training, as a JSON-friendly table.
-- Only the newest `keep` experiences are included.
function _M.save(self, keep)
    local out = { nets = {}, buffer = {} }
    for _, name in ipairs(NETS) do
        local net = { t = self[name].t, layers = {} }
        for l, L in ipairs(self[name]) do net.layers[l] = { w = L.w, m = L.m, v = L.v } end
        out.nets[name] = net
    end
    for _, k in ipairs(SCALARS) do out[k] = self[k] end
    local size = #self.buffer
    for j = math.min(keep or size, size), 1, -1 do       -- oldest first
        out.buffer[#out.buffer + 1] = self.buffer[(self.pos - j) % size + 1]
    end
    return out
end

-- Restore a save() table. Raises an error, changing nothing, if it does not fit.
function _M.load(self, data)
    for _, name in ipairs(NETS) do
        local layers = data.nets[name].layers
        assert(#layers == #self[name], "layer count mismatch")
        for l, L in ipairs(self[name]) do
            assert(#layers[l].w == #L.w, "layer size mismatch")
        end
    end
    for _, name in ipairs(NETS) do
        self[name].t = data.nets[name].t
        for l, L in ipairs(self[name]) do
            local d = data.nets[name].layers[l]
            L.w, L.m, L.v = d.w, d.m, d.v
        end
    end
    for _, k in ipairs(SCALARS) do self[k] = data[k] end
    self.buffer, self.pos = {}, 0
    for _, t in ipairs(data.buffer) do self:remember(t[1], t[2], t[3], t[4], t[5]) end
end

-- Actor weights only: enough to act in another worker or after a restart.
function _M.export(self)
    local out = {}
    for l, L in ipairs(self.actor) do out[l] = L.w end
    return out
end

function _M.import(self, data)
    assert(#data == #self.actor, "layer count mismatch")
    for l, L in ipairs(self.actor) do
        assert(#data[l] == #L.w, "layer size mismatch")
        for k = 1, #L.w do L.w[k] = data[l][k] end
    end
end

return _M
