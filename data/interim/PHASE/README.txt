Each file name contains information about the configuration:
{E}: environment id
The rest can be found in the pik files.

Each video (mp4) has a matching trajectory file (pik) which contains (among other parameters):
'strengths' - [agent0, agent1] strengths
'goals' - agent0 (red) goal, agent1 (green) goal
	'LMO' = put item g[1] (0 blue, 1 pink) on landmark g[2] (0 blue 1 green 2 red 3 yellow). g[3] (1 positive goal, -1 the opposite/negative goal)
	'LMA' = agent g[1] to landmark g[2]
	'TE' = agent g[1] touch agent g[2]-2
'trajectories' - [agent0, agent1, item0, item1, None]. for each entity: initial state + for each timestep - 4 states. each state: (position x, position y, linear velocity x, linear velocity y, angle)
'sizes' - [agent0, agent1 size, item0 size, item1] sizes
'actions' - [agent0, agent1] for each timestep



