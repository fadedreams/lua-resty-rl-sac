-- Toy task: the best action is half of the state.
package.path = "lib/?.lua;" .. package.path
local sac = require "resty.rl.sac"
math.randomseed(1)
local agent = sac.new{ state_dim = 1, action_dim = 1, hidden = 16 }

local function error_now()
    local e = 0
    for i = -10, 10 do
        local s = i / 10
        e = e + math.abs(agent:act({ s }, true)[1] - 0.5 * s)
    end
    return e / 21
end

local before = error_now()
for step = 1, 3000 do
    local s = math.random() * 2 - 1
    local a = agent:act({ s })
    agent:remember({ s }, a, -(a[1] - 0.5 * s) ^ 2 * 4, { s }, true)
    agent:train()
end
local after = error_now()
print(("mean error: %.3f -> %.3f"):format(before, after))
assert(after < 0.15, "did not learn")
-- save() and load() must restore the policy and the experiences
local copy = sac.new{ state_dim = 1, action_dim = 1, hidden = 16 }
copy:load(agent:save(100))
assert(copy:act({ 0.3 }, true)[1] == agent:act({ 0.3 }, true)[1], "policy differs")
assert(#copy.buffer == 100 and copy.buffer[100][3] == agent.buffer[agent.pos][3], "buffer differs")
assert(copy:train())
print("PASS")
