import os
import json



def args_to_flat_dict(args):
    args_dict = vars(args.as_flat())
    for key in args_dict.keys():
        if args_dict[key] is None:
            args_dict[key] = "None"
    return args_dict
