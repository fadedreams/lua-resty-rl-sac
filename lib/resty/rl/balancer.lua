-- Adaptive load balancer for OpenResty, driven by Soft Actor-Critic.
local balancer = require "ngx.balancer"
local sac = require "resty.rl.sac"

local _M = {}
local mt = { __index = _M }

-- opts.servers { {host, port}, ... }  opts.dict  opts.interval (seconds)
function _M.new(opts)
    assert(opts and opts.servers and #opts.servers > 1, "need 2 or more servers")
    local dict = assert(ngx.shared[opts.dict], "lua_shared_dict not found")
    return setmetatable({
        servers = opts.servers, dict = dict, interval = opts.interval or 2,
        decay = opts.decay or 10, learn = opts.learn ~= false,
        state_file = opts.state_file, save_every = opts.save_every or 150, ticks = 0,
    }, mt)
end

local function add(self, k, v) return self.dict:incr(k, v, 0) end

local function take(self, k)
    local v = self.dict:get(k) or 0
    if v ~= 0 then self.dict:incr(k, -v, 0) end
    return v
end

-- Latency estimate used for choosing a server.
local function latency(self, i)
    local v = self.dict:get("ewma" .. i) or 0.001
    if (self.dict:get("conn" .. i) or 0) > 0 then
        -- requests are waiting: the longer it stays silent, the slower it looks
        return math.max(v, ngx.now() - (self.dict:get("since" .. i) or ngx.now()))
    end
    -- idle: fade the old value so the server gets retried
    local age = ngx.now() - (self.dict:get("at" .. i) or ngx.now())
    return math.max(v * math.exp(-math.max(age, 0) / self.decay), 0.001)
end

-- Recent share of failed requests, fading so a failed server is retried.
local function error_rate(self, i)
    local age = ngx.now() - (self.dict:get("eat" .. i) or ngx.now())
    return (self.dict:get("erate" .. i) or 0) * math.exp(-math.max(age, 0) / self.decay)
end

-- Call from balancer_by_lua*. Fewest active connections wins. Errors count
-- against a server, and SAC's correction can shift the score by about 20%.
function _M.balance(self)
    local best, low, ties
    for i = 1, #self.servers do
        local score = ((self.dict:get("conn" .. i) or 0) + 1)
            * (1 + 20 * error_rate(self, i))
            * (self.learn and self.dict:get("p" .. i) or 1)
        if not low or score < low then
            best, low, ties = i, score, 1
        elseif score == low then
            ties = ties + 1
            if math.random(ties) == 1 then best = i end
        end
    end
    local ok, err = balancer.set_current_peer(self.servers[best][1], self.servers[best][2])
    if not ok then return nil, err end
    ngx.ctx.rl_server = best
    if add(self, "conn" .. best, 1) == 1 then
        self.dict:set("since" .. best, ngx.now())
    end
    return true
end

-- Call from log_by_lua*.
function _M.log(self)
    local i = ngx.ctx.rl_server
    if not i then return end
    local rt = tonumber(ngx.var.upstream_response_time) or 0
    add(self, "conn" .. i, -1)
    -- a quick cancel says nothing about the server's speed
    if ngx.status == 499 and rt <= (self.dict:get("ewma" .. i) or 0) then return end
    local failed = ngx.status >= 500 and 1 or 0
    self.dict:set("erate" .. i, 0.9 * error_rate(self, i) + 0.1 * failed)
    self.dict:set("eat" .. i, ngx.now())
    add(self, "n" .. i, 1)
    add(self, "time" .. i, rt)
    if ngx.status >= 500 then
        add(self, "err" .. i, 1)
        rt = math.max(rt, 1)           -- a fast error must not look fast
    end
    -- peak EWMA: jump up at once, come down gradually
    local now = ngx.now()
    local old = self.dict:get("ewma" .. i)
    if old and rt < old then
        local w = math.exp(-math.max(now - self.dict:get("at" .. i), 0) / self.decay)
        rt = old * w + rt * (1 - w)
    end
    self.dict:set("since" .. i, now)     -- it replied, so restart the silence timer
    self.dict:set("ewma" .. i, rt)
    self.dict:set("at" .. i, ngx.now())
end

-- One decision: observe, reward, learn, set new weights.
function _M.tick(self)
    local count = #self.servers
    local state, n, time, errors = {}, 0, 0, 0
    for i = 1, count do
        local ni, ti, ei = take(self, "n" .. i), take(self, "time" .. i), take(self, "err" .. i)
        state[i] = math.min(latency(self, i), 1)
        state[count + i] = (self.dict:get("conn" .. i) or 0) / 100
        state[2 * count + i] = ei / math.max(ni, 1)
        n, time, errors = n + ni, time + ti, errors + ei
    end
    if n == 0 then self.prev_state = nil; return end
    state[3 * count + 1] = n / self.interval / 1000

    if self.prev_state then
        local reward = -math.min((time / n + 5 * errors / n) * 100, 10)
        self.agent:remember(self.prev_state, self.prev_action, reward, state, false)
        for _ = 1, 10 do
            self.agent:train()
            ngx.sleep(0)
        end
    end

    -- each correction is between about 0.82 and 1.22
    local action = self.agent:act(state)
    for i = 1, count do
        self.dict:set("p" .. i, math.exp(0.2 * action[i]))
    end
    self.prev_state, self.prev_action = state, action
end

local function server_list(self)
    local out = {}
    for i, s in ipairs(self.servers) do out[i] = s[1] .. ":" .. s[2] end
    return table.concat(out, ",") .. ";v2"
end

-- Write what SAC has learned. A temp file and rename avoid half-written files.
function _M.save(self)
    local data = self.agent:save(2000)
    data.servers = server_list(self)
    local text = assert(require("cjson.safe").encode(data))
    local tmp = self.state_file .. ".tmp"
    local f = assert(io.open(tmp, "w"))
    assert(f:write(text))
    assert(f:close())
    assert(os.rename(tmp, self.state_file))
end

function _M.load(self)
    local f = io.open(self.state_file, "r")
    if not f then return false end             -- first run
    local text = f:read("*a")
    f:close()
    local data = assert(require("cjson.safe").decode(text))
    assert(data.servers == server_list(self), "saved for different servers")
    self.agent:load(data)
    return true
end

local function try(self, method)
    local ok, err = pcall(method, self)
    if not ok then ngx.log(ngx.ERR, "rl balancer: ", err) end
end

-- Call from init_worker_by_lua*. Only worker 0 learns.
function _M.start(self)
    math.randomseed(ngx.time() + ngx.worker.pid())
    if not self.learn or ngx.worker.id() ~= 0 then return true end
    self.agent = sac.new{
        state_dim = 3 * #self.servers + 1, action_dim = #self.servers, gamma = 0.9,
    }
    if self.state_file then try(self, self.load) end
    local busy = false
    return ngx.timer.every(self.interval, function(premature)
        if busy then return end
        if premature then                      -- nginx is stopping or reloading
            if self.state_file then try(self, self.save) end
            return
        end
        busy = true
        try(self, self.tick)
        self.ticks = self.ticks + 1
        if self.state_file and self.ticks % self.save_every == 0 then
            try(self, self.save)
        end
        busy = false
    end)
end

return _M
