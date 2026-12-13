-- One hash per provider. Redis time keeps all workers on the same clock.
-- ARGV: operation, fresh generation, admitted generation, threshold, cooldown_ms, lease_ms
local key = KEYS[1]
local op, fresh, admitted = ARGV[1], ARGV[2], ARGV[3]
local threshold, cooldown, lease = tonumber(ARGV[4]), tonumber(ARGV[5]), tonumber(ARGV[6])
local clock = redis.call("TIME")
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local fields = redis.call("HMGET", key, "state", "generation", "until_ms")
local state, generation, deadline = fields[1], fields[2], tonumber(fields[3]) or 0

local function transition(next_state, duration)
    state, generation, deadline = next_state, fresh, now + duration
    redis.call("HSET", key, "state", state, "generation", generation,
               "until_ms", deadline, "failures", 0)
end

if op == "acquire" then
    if not state then
        transition("closed", 0)
    elseif state ~= "closed" then
        if now < deadline then
            return {state, "", deadline - now}
        end
        -- Only one caller can claim an expired cooldown or abandoned probe.
        transition("half_open", lease)
    end
    return {state, generation, 0}
end

-- Old in-flight requests must not undo a trip or complete someone else's probe.
if not state or generation ~= admitted or state == "open"
        or (state == "half_open" and now >= deadline) then
    return state or "unknown"
end

if op == "success" then
    if state == "half_open" then
        transition("closed", 0)
    else
        redis.call("HSET", key, "failures", 0)
    end
elseif op == "failure" then
    if state == "half_open" or redis.call("HINCRBY", key, "failures", 1) >= threshold then
        transition("open", cooldown)
    end
elseif op == "ignore" and state == "half_open" then
    -- A rejected query says nothing about service health. Release its probe.
    transition("open", 0)
end
return state
