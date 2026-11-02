#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
An advanced dynamic YAML configuration file generator.

This script reads a Jinja2 template file from a 'jinja' subdirectory and renders it
based on command-line arguments. It then generates a YAML file, saving it into a
subdirectory named after the task's base name.
"""

import os
import argparse
from jinja2 import Environment, FileSystemLoader

def generate_yaml_from_template(template_name, output_filename, context):
    """
    Renders a Jinja2 template and saves it to a file.
    It automatically creates the output directory if it doesn't exist.

    Args:
        template_name (str): The name of the template file (e.g., 'my_template.j2').
        output_filename (str): The name of the output file, including path.
        context (dict): A dictionary containing variables to pass to the template.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    template_folder_path = os.path.join(current_dir, 'jinja')
    
    env = Environment(loader=FileSystemLoader(template_folder_path), trim_blocks=True, lstrip_blocks=True)
    
    try:
        template = env.get_template(template_name)
    except Exception as e:
        # --- FIX: Improved error message for clarity ---
        print(f"   Error: Failed to load template file '{template_name}' from folder '{template_folder_path}'.")
        print(f"   Please ensure the file exists and the folder structure is correct.")
        print(f"   Details: {e}")
        return

    rendered_yaml = template.render(context)
    
    

    print(output_filename)
    output_filename = os.path.join(current_dir, output_filename)
    print(output_filename)
    output_dir = os.path.dirname(output_filename)
    print(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    with open(output_filename, 'w', encoding='utf-8') as f:
        f.write(rendered_yaml)
        f.flush()  # Good practice: flush application buffer to OS buffer
        os.fsync(f.fileno()) # The real deal: force OS to write this file to disk
            


    # --- FIX: Improved success message for clarity ---
    full_template_path = os.path.join(template_folder_path, template_name)
    print(f"   Success!")
    print(f"   - Template read: '{full_template_path}'")
    print(f"   - File generated: '{output_filename}'")
    print(f"   - Using context: {context}")


def main():
    """
    Main function to parse command-line arguments and invoke the generator.
    """
    # --- FIX: Updated epilog to match new arguments and behavior ---
    epilog_text = """
--- Usage Examples ---

1. Generate a 'chartqa' config using the Chain-of-Thought (cot) strategy:
   
   python %(prog)s --base chartqa --strategy cot --k 8 --passk-values 1 5 8 --temperature 0.2

   This will create the file 'chartqa/chartqa_cot_k8.yaml'.

2. Generate a 'chartqa' config using the Direct Answer strategy:

   python %(prog)s --base chartqa --strategy direct_answer --k 5 --passk-values 1 5 --temperature 0.5

   This will create the file 'chartqa/chartqa_direct_answer_k5.yaml'.

3. Generate a config for a different task and specify a custom output file:

   python %(prog)s --base docvqa --strategy cot --k 10 --passk-values 5 10 --output experiments/my_docvqa_run.yaml

   This will create the 'experiments' directory (if needed) and save the file as 'my_docvqa_run.yaml'.
"""

    parser = argparse.ArgumentParser(
        description="A powerful script to dynamically generate YAML configuration files for evaluation tasks from a Jinja2 template.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=epilog_text
    )
    
    # Your updated argument names are kept
    parser.add_argument(
        '--base',
        type=str,
        required=True,
        help="The base name for the task, e.g., 'chartqa' or 'docvqa'."
    )
    parser.add_argument(
        '--strategy',
        type=str,
        required=True,
        choices=['direct_answer', 'cot'],
        help="The strategy to use. This choice affects `max_new_tokens`, `post_prompt`, and the `process_results` function.\nChoices: 'direct_answer', 'cot'."
    )
    parser.add_argument(
        '--k',
        type=int,
        required=True,
        help="The main pass@k value. Used for 'task', 'repeats', and 'filter_list'."
    )
    parser.add_argument(
        '--passk-values',
        type=int,
        nargs='+',
        required=True,
        help="One or more integers used to generate corresponding pass@k metrics in the metric_list.\nExample: --passk-values 2 5 8"
    )
    parser.add_argument(
        '--template',
        type=str,
        default='base.yaml.j2',
        help="The name of the input template file (default: base.yaml.j2) under the 'jinja' folder."
    )
    parser.add_argument(
        '--temperature',
        type=str,
        default='0.2',
        help="The name of the input template file (default: base.yaml.j2) under the 'jinja' folder."
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        # --- FIX: Updated help text to reflect subdirectory creation ---
        help="The name of the output YAML file.\n(Default: auto-generated under a directory named after the base name, e.g., 'chartqa/chartqa_cot_k8.yaml')"
    )

    args = parser.parse_args()

    # This logic is correct for your new choices
    strategy_for_template = 'direct_answer' if args.strategy == 'direct_answer' else 'cot'

    # --- CRITICAL FIX: Use args.base and args.passk_values ---
    context = {
        'base_name': args.base,
        'strategy': strategy_for_template,
        'k': args.k,
        'temperature': args.temperature,
        'pass_k_values': sorted(args.passk_values)
    }

    if args.output:
        output_filename = args.output
    else:
        # --- CRITICAL FIX: Use args.base to construct the path ---
        output_filename = os.path.join(
            args.base, 
            f"{args.base}_{args.strategy}_pass@{args.k}.yaml"
        )

    generate_yaml_from_template(args.template, output_filename, context)


if __name__ == "__main__":
    # Before running, ensure Jinja2 is installed
    # pip install Jinja2
    main()