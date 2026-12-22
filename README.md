# lua-resty-rl-sac

**An adaptive load balancer for OpenResty that uses Soft Actor-Critic (SAC) reinforcement learning.**

Each request goes to the backend with the fewest active connections, with a penalty for recent errors. SAC watches latency, connections, errors and request rate, and learns only a small per-server correction (about 20%). Written in pure Lua.

This project is for education, research and learning, and a base to build bigger ideas on.

## Load balancer

Copy `lib/resty` to a directory on your `lua_package_path`. Inside `http {}`:

```nginx
lua_shared_dict rl 1m;

init_by_lua_block {
    lb = require("resty.rl.balancer").new{
        dict = "rl",
        servers = { {"10.0.0.1", 80}, {"10.0.0.2", 80}, {"10.0.0.3", 80} },
    }
}
init_worker_by_lua_block { assert(lb:start()) }

upstream backend {
    server 0.0.0.1;   # placeholder
    balancer_by_lua_block { assert(lb:balance()) }
}

server {
    listen 80;
    location / {
        proxy_pass http://backend;
        proxy_next_upstream off;
        log_by_lua_block { lb:log() }
    }
}
```

`new()` takes `dict`, `servers` (IP and port), `interval` (seconds between
decisions, default 2), `decay` (latency memory in seconds, default 10) and
`learn` (`false` turns SAC off, to compare against the heuristic alone). Use one balancer per shared dict.

The reward is average response time, with a penalty for 5xx errors. There are
no retries or health checks.

### Keeping what was learned

Pass `state_file` to `new()`:

```lua
state_file = "/var/lib/nginx-rl/state.json"
```

The directory must be writable by the nginx worker user, and `lua-cjson` is
required. On Debian or Ubuntu:

```
apt install lua-cjson
install -d -o www-data -g www-data /var/lib/nginx-rl
```

| what | where |
|---|---|
| networks and newest 2000 experiences | RAM, copied to `state_file` |
| penalties, latency estimates, connection counts | RAM only |

* The file is written every `save_every` decisions (default 150, about 5
  minutes) and when nginx shuts down cleanly.
* Worker 0 loads it automatically on start. A successful load logs nothing.
* If the file is missing, SAC starts fresh. If it cannot be used (for example
  the server list changed), SAC starts fresh and logs an `rl balancer:` error.
* A crash loses what was learned since the last save, and so can a reload.
* Without `state_file`, nothing is saved. Delete the file to start fresh.

## SAC library

The balancer is built on `resty.rl.sac`, which can also be used by itself.

## Usage

```lua
local sac = require "resty.rl.sac"
local agent = sac.new{ state_dim = 4, action_dim = 2 }

local action = agent:act(state)     -- each value in [-1, 1]
-- apply the action, then measure the reward and the next state
agent:remember(state, action, reward, next_state, done)
agent:train()
```

States are Lua arrays of numbers. Scale them to roughly -1..1.

## Options

| option | default | meaning |
|---|---|---|
| `state_dim` | required | number of values in a state |
| `action_dim` | required | number of values in an action |
| `hidden` | 32 | size of each of the two hidden layers |
| `gamma` | 0.99 | how much future reward counts |
| `tau` | 0.005 | target critic update speed |
| `lr` | 0.003 | learning rate |
| `batch` | 32 | samples per training step |
| `capacity` | 10000 | replay buffer size |
| `alpha` | 0.2 | starting temperature, tuned automatically |

## Methods

| method | what it does |
|---|---|
| `agent:act(state, deterministic)` | choose an action |
| `agent:remember(state, action, reward, next_state, done)` | store one experience |
| `agent:train()` | one gradient step; `false` until there is a full batch |
| `agent:export()` | actor weights as a Lua table |
| `agent:import(data)` | load actor weights (same network sizes) |

`export()` does not include the critics or the replay buffer.

## Using SAC in nginx

`train()` blocks its worker, so call it from an `ngx.timer`, not during a
request. Each worker has its own Lua memory: train in one worker and share
`export()` through a `lua_shared_dict`.

## Test

```
luajit test/test_sac.lua
luajit test/test_balancer.lua
```

## Limitations

Meant for small problems. The tests use a toy task and a simulated nginx, not real traffic.

## Author

fadedreams

## License

BSD 2-Clause. See `LICENSE`.
