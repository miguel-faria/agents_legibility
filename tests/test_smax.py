#! /usr/bin/env python

import jax

from jaxmarl import make
from jaxmarl.environments.smax import map_name_to_scenario


def main():
	
	scenario = map_name_to_scenario("3m")
	print(scenario)
	env = make(
			"HeuristicEnemySMAX",
			enemy_shoots=True,
			scenario=scenario,
			use_self_play_reward=False,
			walls_cause_death=True,
			see_enemy_actions=False,
	)
	
	rng_key = jax.random.PRNGKey(123)
	keys = jax.random.split(rng_key, env.num_allies + 1)
	rng_key, key = keys[0], keys[1]

	obs, state = env.reset(key)
	print(obs['ally_0'].shape)
	print(state)
	print([env.action_space(agent).sample(key) for agent in env.agents])
	

if __name__ == "__main__":
	main()
