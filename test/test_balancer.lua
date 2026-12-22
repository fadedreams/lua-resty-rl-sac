-- Runs the balancer against a fake nginx where server 1 is slow.
package.path = "lib/?.lua;" .. package.path
local data, peer, now = {}, nil, 0
local dict = {
    get = function(_, k) return data[k] end,
    set = function(_, k, v) data[k] = v end,
    incr = function(_, k, v, init) data[k] = (data[k] or init) + v; return data[k] end,
}
ngx = { shared = { lb = dict }, ctx = {}, var = {}, status = 200,
        sleep = function() end, now = function() return now end }
package.loaded["ngx.balancer"] = {
    set_current_peer = function(host) peer = host; return true end,
}
local rl = require "resty.rl.balancer"
local sac = require "resty.rl.sac"
math.randomseed(1)

local lb = rl.new{ dict = "lb", servers = { {"a", 80}, {"b", 80}, {"c", 80} } }
lb.agent = sac.new{ state_dim = 10, action_dim = 3, gamma = 0.9 }
local hits = { a = 0, b = 0, c = 0 }
for _ = 1, 300 do
    local open = {}
    for r = 1, 100 do
        now = now + 0.02
        ngx.ctx = {}
        assert(lb:balance())
        hits[peer] = hits[peer] + 1
        open[#open + 1] = { ngx.ctx, peer }
        if #open > 5 or r == 100 then      -- keep a few requests in flight
            repeat
                local req = table.remove(open, 1)
                ngx.ctx = req[1]
                ngx.var.upstream_response_time = req[2] == "a" and "0.5" or "0.05"
                lb:log()
            until r < 100 or #open == 0
        end
    end
    lb:tick()
end
print(("requests: slow=%d fast=%d fast=%d"):format(hits.a, hits.b, hits.c))
assert(hits.a < hits.b and hits.a < hits.c, "slow server got too much")
assert(data.conn1 == 0 and data.conn2 == 0 and data.conn3 == 0, "leaked counters")
-- hung server: "a" looks fastest, then never replies again
data = {}
for i = 1, 3 do
    data["ewma" .. i], data["at" .. i] = i == 1 and 0.05 or 0.06, now
end
local stuck = 0
for _ = 1, 3000 do                         -- 60 simulated seconds
    now = now + 0.02
    ngx.ctx = {}
    assert(lb:balance())
    if peer == "a" then
        stuck = stuck + 1
    else
        ngx.var.upstream_response_time = "0.05"
        lb:log()
    end
end
print("requests stuck on hung server: " .. stuck)
assert(stuck <= 3, "hung server kept receiving requests")
-- a quick cancel must not change the latency or the silence timer
data = { ewma1 = 0.5, at1 = now, since1 = now - 1, conn1 = 1 }
ngx.ctx, ngx.status = { rl_server = 1 }, 499
ngx.var.upstream_response_time = "0.01"
lb:log()
assert(data.conn1 == 0 and data.ewma1 == 0.5 and data.since1 == now - 1, "cancel counted")
print("PASS")
