def setup():
    # The policy creates an otherwise unused environment to infer tensor dimensions.
    # Change only its agent count and close it with the original code. Actual trials are unchanged.
    import inspect,textwrap
    from pufferlib.planning import policy
    f=policy.PPOPlanner.__init__
    s=textwrap.dedent(inspect.getsource(f))
    assert s.count('policy_env = Drive(')==1
    scope={};exec(s.replace('super()', 'super(PPOPlanner,self)').replace('policy_env = Drive(','policy_env = Drive(num_agents=1,'),vars(policy),scope)
    policy.PPOPlanner.__init__=scope['__init__']
