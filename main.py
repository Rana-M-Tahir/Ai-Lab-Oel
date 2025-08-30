import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Define the input and output variables
natural_light = ctrl.Antecedent(np.arange(0, 11, 1), 'natural_light')
occupancy = ctrl.Antecedent(np.arange(0, 11, 1), 'occupancy')
light_intensity = ctrl.Consequent(np.arange(0, 101, 1), 'light_intensity')

# Define the fuzzy membership functions
natural_light['dark'] = fuzz.trimf(natural_light.universe, [0, 0, 5])
natural_light['dim'] = fuzz.trimf(natural_light.universe, [0, 5, 10])
natural_light['bright'] = fuzz.trimf(natural_light.universe, [5, 10, 10])

occupancy['low'] = fuzz.trimf(occupancy.universe, [0, 0, 5])
occupancy['medium'] = fuzz.trimf(occupancy.universe, [0, 5, 10])
occupancy['high'] = fuzz.trimf(occupancy.universe, [5, 10, 10])

light_intensity['off'] = fuzz.trimf(light_intensity.universe, [0, 0, 25])
light_intensity['low'] = fuzz.trimf(light_intensity.universe, [0, 25, 50])
light_intensity['medium'] = fuzz.trimf(light_intensity.universe, [25, 50, 75])
light_intensity['high'] = fuzz.trimf(light_intensity.universe, [50, 75, 100])
light_intensity['max'] = fuzz.trimf(light_intensity.universe, [75, 100, 100])

# Define the fuzzy rules (fixed conflicts)
rule1 = ctrl.Rule(natural_light['dark'] & occupancy['high'], light_intensity['max'])
rule2 = ctrl.Rule(natural_light['dark'] & occupancy['medium'], light_intensity['high'])
rule3 = ctrl.Rule(natural_light['dim'] & occupancy['medium'], light_intensity['medium'])
rule4 = ctrl.Rule(natural_light['dim'] & occupancy['low'], light_intensity['low'])
rule5 = ctrl.Rule(natural_light['bright'] & occupancy['low'], light_intensity['off'])

# Create and simulate the control system
light_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
light_simulation = ctrl.ControlSystemSimulation(light_ctrl)

# Example usage
light_simulation.input['natural_light'] = 3  # Example: dim environment
light_simulation.input['occupancy'] = 7      # Example: many people
light_simulation.compute()

print(f"Predicted Light Intensity: {light_simulation.output['light_intensity']:.2f}")

