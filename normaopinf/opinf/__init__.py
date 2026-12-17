import argparse
import sys
import os
from copy import deepcopy
from normaopinf.opinf.multi_reg import multi_regselect
from normaopinf.opinf.exact_neumann import subtract_projected_neumann_force
from normaopinf.opinf._mass_matrix import SparseMatrixWeightedL2Orthogonalizer, component_mass_blocks, prepare_mass_matrix
from scipy import sparse

import numpy as np
import opinf
import romtools
import nnopinf
import nnopinf.operators
import nnopinf.models
import nnopinf.training

import normaopinf
import normaopinf.readers
import normaopinf.calculus
import normaopinf.parser
import normaopinf.opinf.models as opinf_models


# ANSI escape codes for bold and blue text
BOLD_BLUE ='\033[0;34m'  # Bold blue
RESET = '\033[0m'         # Reset to default

def reshape_snapshots(snapshots):
    snapshots = np.reshape(snapshots,(snapshots.shape[0],np.prod(snapshots.shape[1::])))
    return snapshots


def train_model(
    opinf_settings,
    output_dir,
    ensemble_id,
    uhat,
    uhat_ddots,
    uhat_sidesets,
    initialization_model=None,
):
    rom_dim = uhat.shape[0]
    architecture_settings = opinf_settings["architecture"]
    n_hidden_layers = architecture_settings["n-hidden-layers"]
    n_neurons_per_layer = architecture_settings["n-neurons-per-layer"]
    if n_neurons_per_layer in (None, "auto"):
        n_neurons_per_layer = 2 * rom_dim
    n_inputs = rom_dim
    n_outputs = rom_dim
    model_structure = architecture_settings["model-structure"]

    # Design operators for the state.
    #NpdMlp = nnopinf.operators.NpdOperator(
    #    n_hidden_layers, n_neurons_per_layer, n_inputs, n_outputs
    #)
    x_input = nnopinf.variables.Variable(size=rom_dim,name='x',normalization_strategy='MaxAbs')
    target = nnopinf.variables.Variable(size=rom_dim,name='y',normalization_strategy='MaxAbs')
    x_input.set_data(reshape_snapshots(uhat).transpose())
    target.set_data(reshape_snapshots(uhat_ddots).transpose())
    name = "stiffness-" + str(ensemble_id)
    if model_structure == "SpdOperator":
        NpdMlp = nnopinf.operators.SpdOperator(
            acts_on=x_input,
            depends_on=(x_input,),
            n_hidden_layers=n_hidden_layers,
            n_neurons_per_layer=n_neurons_per_layer,
            positive=False,
            name=name,
        )
    elif model_structure == 'PsdLagrangianOperator':
        NpdMlp = nnopinf.operators.PsdLagrangianOperator(
            acts_on=x_input,
            depends_on=(x_input,),
            n_hidden_layers=n_hidden_layers,
            n_neurons_per_layer=n_neurons_per_layer,
            positive=False,
            name=name,
        )
    elif model_structure == 'NNOperator':
        NpdMlp = nnopinf.operators.StandardOperator(
            n_outputs=rom_dim,
            depends_on=(x_input,),
            n_hidden_layers=n_hidden_layers,
            n_neurons_per_layer=n_neurons_per_layer,
            name=name,
        )

    # Create models for sidesets and wrap for OpInf.
    my_operators = [NpdMlp]
    sidesets = list(uhat_sidesets.keys())
    inputs = {}
    my_vars = [x_input]
    for sideset in sidesets:
       #inputs["u-" + sideset] = reshape_snapshots(uhat_sidesets[sideset]).transpose()
        # print(uhat_sidesets[sideset].shape)
       n_sideset_inputs = uhat_sidesets[sideset].shape[0]
        ##op = nnopinf.operators.MatrixOperator(
       #     n_hidden_layers,
       #     n_neurons_per_layer,
       #     n_sideset_inputs,
       #     (n_outputs, n_sideset_inputs),
       # )
       sideset_var = nnopinf.variables.Variable(size=n_sideset_inputs,name='u-' + sideset,normalization_strategy='MaxAbs')
       name = "BC-" + str(sideset) + '-' + str(ensemble_id)
       op = nnopinf.operators.MatrixOperator(acts_on=sideset_var,depends_on=(sideset_var,),n_outputs=rom_dim,n_hidden_layers=0,n_neurons_per_layer=n_neurons_per_layer,name=name)
       sideset_var.set_data(  reshape_snapshots(uhat_sidesets[sideset]).transpose() )
       my_vars.append(sideset_var)
       my_operators.append(op)

    my_model = nnopinf.models.Model(my_operators)

    # Construct training data and train.
    if os.path.isdir(output_dir):
        pass
    else:
        os.makedirs(output_dir)

    training_settings = prepare_nnopinf_training_settings(
        opinf_settings["neural-network-training-settings"]
    )

    nnopinf.training.train(
        my_model,
        variables = my_vars,
        y=target,
        training_settings=training_settings,
    )




def formatRed(skk):
    return "\033[91m {}\033[00m".format(skk)


def get_acceptable_opinf_settings():
  acceptable_settings = {}
  #OpInf model type
  acceptable_settings['model-type'] = ['linear','quadratic','cubic','symmetric linear','neural-network']

  #If OpInf model has forcing
  acceptable_settings['forcing'] = [True,False]

  # How we truncate the bases for the main domain
  acceptable_settings['truncation-type'] = ['size','energy']

  # How we truncate the bases for the boundary
  acceptable_settings['boundary-truncation-type'] = ['size','energy']

  # If we make per DOF bases, or if we split. This is applied to both sideset and
  # volume snapshots
  acceptable_settings['trial-space-splitting-type'] = ['split','combined']

  # How we compute the acceleration (either from snapshots or finite difference of displacement)
  acceptable_settings['acceleration-computation-type'] = ['acceleration-snapshots','finite-difference']
  # Whether to save sideset bases in the output npz
  acceptable_settings['save-sideset-bases'] = [True, False]
  # How we scale boundary input snapshots (sideset displacement/force)
  acceptable_settings['input-scale'] = ['none','rms']
  acceptable_settings['neumann-forcing'] = ['learned', 'exact-projection']
  return acceptable_settings


def get_acceptable_architecture_settings():
  acceptable_settings = {}
  acceptable_settings["model-structure"] = [
        "PsdLagrangianOperator",
        "SpdOperator",
        "NNOperator"]
  return acceptable_settings


def get_acceptable_optimizer_methods():
  return ["ADAM", "LBFGS", "SR1", "TR-NEWTON", "MIXED"]


def get_default_neural_network_training_settings():
  settings = deepcopy(nnopinf.training.get_default_settings())
  optimizer_settings = {
      "method": settings.pop("optimizer"),
      "num-epochs": settings.pop("num-epochs"),
      "batch-size": settings.pop("batch-size"),
      "learning-rate": settings.pop("learning-rate"),
      "weight-decay": settings.pop("weight-decay"),
      "lr-decay": settings.pop("lr-decay"),
      "LBFGS-acceleration": {
          "enabled": settings.pop("LBFGS-acceleration"),
          "acceleration-epoch-frequency": settings.pop(
              "LBFGS-acceleration-epoch-frequency"
          ),
          "acceleration-iterations": settings.pop(
              "LBFGS-acceleration-iterations"
          ),
      },
  }
  settings["optimizer"] = optimizer_settings
  return settings


def prepare_nnopinf_training_settings(training_settings):
  prepared_settings = deepcopy(training_settings)
  optimizer_settings = prepared_settings.pop("optimizer")
  lbfgs_settings = optimizer_settings.get("LBFGS-acceleration", {})
  prepared_settings["optimizer"] = optimizer_settings["method"]
  prepared_settings["num-epochs"] = optimizer_settings["num-epochs"]
  prepared_settings["batch-size"] = optimizer_settings["batch-size"]
  prepared_settings["learning-rate"] = optimizer_settings["learning-rate"]
  prepared_settings["weight-decay"] = optimizer_settings["weight-decay"]
  prepared_settings["lr-decay"] = optimizer_settings["lr-decay"]
  prepared_settings["LBFGS-acceleration"] = lbfgs_settings.get("enabled", False)
  prepared_settings["LBFGS-acceleration-epoch-frequency"] = lbfgs_settings.get(
      "acceleration-epoch-frequency", 1000
  )
  prepared_settings["LBFGS-acceleration-iterations"] = lbfgs_settings.get(
      "acceleration-iterations", 50
  )
  return prepared_settings


def check_valid_neural_network_training_settings(opinf_settings):
  assert "neural-network-training-settings" in opinf_settings, formatRed(
      "Error processing OpInf settings: required key neural-network-training-settings was not found"
  )
  training_settings = opinf_settings["neural-network-training-settings"]
  assert isinstance(training_settings, dict), formatRed(
      "Error processing OpInf settings: neural-network-training-settings must be a dict"
  )
  old_training_keys = [
      "num-epochs",
      "batch-size",
      "learning-rate",
      "weight-decay",
      "lr-decay",
      "LBFGS-acceleration",
      "LBFGS-acceleration-epoch-frequency",
      "LBFGS-acceleration-iterations",
  ]
  for key in old_training_keys:
      assert key not in training_settings, formatRed(
          "Error processing OpInf settings: "
          + str(key)
          + " must be under neural-network-training-settings/optimizer"
      )
  for key in ["model-name", "output-path", "resume", "optimizer"]:
      assert key in training_settings, formatRed(
          "Error processing OpInf settings: required neural-network-training-settings key "
          + str(key)
          + " was not found"
      )

  optimizer_settings = training_settings["optimizer"]
  assert isinstance(optimizer_settings, dict), formatRed(
      "Error processing OpInf settings: optimizer must be a dict"
  )
  for key in ["LBFGS-acceleration-epoch-frequency", "LBFGS-acceleration-iterations"]:
      assert key not in optimizer_settings, formatRed(
          "Error processing OpInf settings: "
          + str(key)
          + " must be under optimizer/LBFGS-acceleration"
      )
  for key in [
      "method",
      "num-epochs",
      "batch-size",
      "learning-rate",
      "weight-decay",
      "lr-decay",
  ]:
      assert key in optimizer_settings, formatRed(
          "Error processing OpInf settings: required optimizer key "
          + str(key)
          + " was not found"
      )

  assert optimizer_settings["method"] in get_acceptable_optimizer_methods(), formatRed(
      "Error processing OpInf settings: optimizer method "
      + str(optimizer_settings["method"])
      + " is not valid \nAcceptable options are: "
      + str(get_acceptable_optimizer_methods())
  )
  assert isinstance(optimizer_settings["num-epochs"], int), formatRed(
      "Error processing OpInf settings: num-epochs must be an int"
  )
  assert optimizer_settings["num-epochs"] > 0, formatRed(
      "Error processing OpInf settings: num-epochs must be > 0"
  )
  assert isinstance(optimizer_settings["batch-size"], int), formatRed(
      "Error processing OpInf settings: batch-size must be an int"
  )
  assert optimizer_settings["batch-size"] > 0, formatRed(
      "Error processing OpInf settings: batch-size must be > 0"
  )
  for key in ["learning-rate", "weight-decay", "lr-decay"]:
      assert isinstance(optimizer_settings[key], (int, float)), formatRed(
          "Error processing OpInf settings: " + str(key) + " must be numeric"
      )

  if optimizer_settings["method"] == "ADAM":
      assert "LBFGS-acceleration" in optimizer_settings, formatRed(
          "Error processing OpInf settings: required optimizer key LBFGS-acceleration was not found"
      )
      lbfgs_settings = optimizer_settings["LBFGS-acceleration"]
      assert isinstance(lbfgs_settings, dict), formatRed(
          "Error processing OpInf settings: LBFGS-acceleration must be a dict"
      )
      for key in [
          "enabled",
          "acceleration-epoch-frequency",
          "acceleration-iterations",
      ]:
          assert key in lbfgs_settings, formatRed(
              "Error processing OpInf settings: required LBFGS-acceleration key "
              + str(key)
              + " was not found"
          )
      assert isinstance(lbfgs_settings["enabled"], bool), formatRed(
          "Error processing OpInf settings: LBFGS-acceleration enabled must be a bool"
      )
      for key in ["acceleration-epoch-frequency", "acceleration-iterations"]:
          assert isinstance(lbfgs_settings[key], int), formatRed(
              "Error processing OpInf settings: " + str(key) + " must be an int"
          )
          assert lbfgs_settings[key] > 0, formatRed(
              "Error processing OpInf settings: " + str(key) + " must be > 0"
          )



def check_valid_settings_for_getting_snapshots(opinf_settings):
  required_keys = ['fom-yaml-file','training-data-directories','training-skip-steps','stop-training-time']

  # Check that keys exist
  opinf_keys = list(opinf_settings.keys())
  for key in required_keys:
      assert key in opinf_keys, formatRed("Error processing OpInf settings: required key " + str(key) + " was not found")

  # Check that keys types are correct
  assert isinstance(opinf_settings['fom-yaml-file'],str) ,"fom-yaml-file must be a string"
  assert isinstance(opinf_settings['training-data-directories'],list), "training-data-directories must be a list"
  assert isinstance(opinf_settings['training-skip-steps'],int), "training-skip-steps must be an int"
  assert (isinstance(opinf_settings['stop-training-time'],float) or opinf_settings['stop-training-time'] == 'end'), "stop-training-time must be a float or 'end'"


def check_valid_settings(opinf_settings):
  opinf_settings.setdefault('neumann-forcing', 'learned')
  if 'input-scale' not in opinf_settings:
      opinf_settings['input-scale'] = 'none'
  if 'save-sideset-bases' not in opinf_settings:
      opinf_settings['save-sideset-bases'] = False
  required_keys = [
     'fom-yaml-file','training-data-directories','training-skip-steps',
     'model-type','forcing','truncation-type','truncation-value',
     'boundary-truncation-type','boundary-truncation-value',
     'regularization-parameter','model-name','trial-space-splitting-type',
     'acceleration-computation-type'
  ]

  opinf_keys = list(opinf_settings.keys())
  for key in required_keys:
      assert key in opinf_keys, formatRed("Error processing OpInf settings: required key " + str(key) + " was not found")

  acceptable_settings = get_acceptable_opinf_settings()

  for key in list(acceptable_settings.keys()):
      assert opinf_settings[key] in acceptable_settings[key], formatRed("Error processing OpInf settings: key " + str(opinf_settings[key]) + " is not valid \n" +  "Acceptable options are: " + str(acceptable_settings[key]))


  if opinf_settings.get("model-type") == "neural-network":
        assert "architecture" in opinf_settings, formatRed(
            "Error processing OpInf settings: required key architecture was not found"
        )
        architecture_settings = opinf_settings["architecture"]
        assert isinstance(architecture_settings, dict), formatRed(
            "Error processing OpInf settings: architecture must be a dict"
        )
        required_architecture_keys = [
            "model-structure",
            "n-hidden-layers",
            "n-neurons-per-layer",
        ]
        for key in required_architecture_keys:
            assert key in architecture_settings, formatRed(
                "Error processing OpInf settings: required architecture key "
                + str(key)
                + " was not found"
            )
        acceptable_architecture_settings = get_acceptable_architecture_settings()
        for key in list(acceptable_architecture_settings.keys()):
            assert architecture_settings[key] in acceptable_architecture_settings[key], formatRed(
                "Error processing OpInf settings: architecture key "
                + str(architecture_settings[key])
                + " is not valid \n"
                + "Acceptable options are: "
                + str(acceptable_architecture_settings[key])
            )
        assert isinstance(architecture_settings["n-hidden-layers"], int), formatRed(
            "Error processing OpInf settings: n-hidden-layers must be an int"
        )
        assert architecture_settings["n-hidden-layers"] > 0, formatRed(
            "Error processing OpInf settings: n-hidden-layers must be > 0"
        )
        n_neurons = architecture_settings["n-neurons-per-layer"]
        assert n_neurons == "auto" or isinstance(n_neurons, int), formatRed(
            "Error processing OpInf settings: n-neurons-per-layer must be an int or 'auto'"
        )
        if isinstance(n_neurons, int):
            assert n_neurons > 0, formatRed(
                "Error processing OpInf settings: n-neurons-per-layer must be > 0"
            )
        check_valid_neural_network_training_settings(opinf_settings)

  if opinf_settings['neumann-forcing'] == 'exact-projection':
      if (opinf_settings['model-type'] != 'neural-network' or
          opinf_settings['architecture']['model-structure'] != 'PsdLagrangianOperator' or
          opinf_settings['forcing'] or 'mass-file' not in opinf_settings or
          opinf_settings['trial-space-splitting-type'] != 'combined' or
          opinf_settings['acceleration-computation-type'] != 'acceleration-snapshots'):
          raise ValueError('Exact Neumann forcing requires SPSD NN-OpInf, forcing: false, mass-file, combined basis and acceleration snapshots')


def get_example_opinf_settings():
  settings = {}
  # Name of FOM yaml file from which to create OpInf ROM
  settings['fom-yaml-file'] = "torsion-2.yaml"
  # List of paths to where the training data is
  settings['training-data-directories'] = [os.getcwd()]

  # how many files to skip when loading training data, e.g., [files = files[::skip]]
  settings['training-skip-steps'] = 1

  # Type of ROM to create
  settings['model-type'] = 'linear'
  settings['architecture'] = {
      'model-structure': 'PsdLagrangianOperator',
      'n-hidden-layers': 2,
      'n-neurons-per-layer': 'auto',
  }
  # How to scale sideset displacement/force inputs
  settings['input-scale'] = 'none'

  # If ROM has forcing
  settings['forcing'] =  False

  # How to truncate the main domain
  settings['truncation-type'] = 'energy'
  settings['truncation-value'] = 0.9999

  # How to truncate the boundary
  settings['boundary-truncation-type'] =  'energy'
  settings['boundary-truncation-value'] = 0.9999

  # How to regularize ('automatic' or float for regularization parameter)
  settings['regularization-parameter'] =  'automatic'

  # How to split the trial space
  settings['trial-space-splitting-type'] = 'split'

  # How to compute the acceleration target (acceleration-snapshots or finite-difference)
  settings['acceleration-computation-type'] = 'acceleration-snapshots'

  # Name of the operator
  settings['model-name'] = 'opinf-operator'
  return settings



def get_default_neural_network_settings():
  return get_default_neural_network_training_settings()


###In development
def non_parametric_fit_with_grid_search_beta(opinf_model: opinf.models.ContinuousModel,
                                        x: np.ndarray, xdot: np.ndarray, xddot: np.ndarray,
                                        bcs : np.ndarray, times: np.ndarray , regularization_parameters_to_try:np.ndarray = np.logspace(-5,5,5)):

   print(f"Performing grid search")
   ## Store errors for different regularization parameters
   errors = np.zeros(regularization_parameters_to_try.size**3)

   # Create an extension of the time window to run ROMs into the future
   extend_window_ratio = 1
   times_extended = times*1
   dt = times[1] - times[0]
   n_steps = times.size
   for i in range(1,extend_window_ratio):
     time_window = times_extended[-1] + (times - times[0]) + dt
     times_extended = np.append(times_extended,time_window)
   assert(np.allclose(times_extended[0:times.size],times))

   # Loop over regularization parameters, fit, and test
   for counter,regularization_parameter in enumerate(regularization_parameters_to_try):
     for counter2,regularization_parameter2 in enumerate(regularization_parameters_to_try):
       for counter3,regularization_parameter3 in enumerate(regularization_parameters_to_try):
         # Create regularization solver
         if opinf_model.H_ is None:
           solver = opinf.lstsq.L2Solver(regularizer=regularization_parameter)
         else:
           solver = opinf.lstsq.L2DecoupledSolver(regularizer=[regularization_parameter,regularization_parameter2,regularization_parameter3])
         opinf_model.solver = solver

         # Fit
         opinf_model.fit(states=x, ddts=xddot,inputs=bcs)
         u0 = x[:,0]

         # Create wrapper for forward evaluation of the model
         if opinf_model.H_ is None:
             opInfForwardModel = normaopinf.opinf.models.LinearOpInfRom( opinf_model.A_.entries, opinf_model.B_.entries)
         elif opinf_model.G_ is None:
             opInfForwardModel = normaopinf.opinf.models.QuadraticOpInfRom( opinf_model.A_.entries, opinf_model.B_.entries,opinf_model.H_.expand_entries(opinf_model.H_.entries),opinf_model)
         else:
             opInfForwardModel = normaopinf.opinf.models.CubicOpInfRom( opinf_model.A_.entries, opinf_model.B_.entries,opinf_model.H_.expand_entries(opinf_model.H_.entries),opinf_model.G_.expand_entries(opinf_model.G_.entries), opinf_model)

         def bc_hook(step):
           step_to_get = min(step,bcs.shape[1] - 1)
           return bcs[:,step_to_get]

         # Test forward simulation
         test_states = opInfForwardModel.advance_n_steps_newmark( x[:,0], xdot[:,0], xddot[:,0], dt,int( n_steps * extend_window_ratio) ,bc_hook)

         # Check if we blew up
         if (np.any(np.isnan(test_states)) or  np.any(np.abs(test_states) > 1e5)):
           print('Dedected NaN in solution')
           errors[counter] = 1e10
         else:
           errors[counter] = np.linalg.norm(test_states[:,0:times.size] - x) / np.linalg.norm(x)

         print(f"Error: {errors[counter]:.4e}, Regularization Parameter 1: {regularization_parameter:.4e}, Regularization Parameter 2: {regularization_parameter2:.4e}, Regularization Parameter 3: {regularization_parameter3:.4e}")
         counter += 1
   optimal_case = np.nanargmin(errors)
   optimal_regularization_parameter = regularization_parameters_to_try[optimal_case]
   best_error = np.nanmin(errors)
   print('Best regularization parameter = ' + str(optimal_regularization_parameter))
   print('Error = ' + str(best_error))
   if opinf_model.H_ is None:
     solver = opinf.lstsq.L2Solver(regularizer=optimal_regularization_parameter)
   else:
     solver = opinf.lstsq.L2Solver(regularizer=optimal_regularization_parameter)
     #solver = opinf.lstsq.L2DecoupledSolver(regularizer=[optimal_regularization_parameter,1000.*optimal_regularization_parameter])

   opinf_model.solver = solver
   opinf_model.fit(states=x, ddts=xddot,inputs=bcs)
   return opinf_model




def non_parametric_fit_with_grid_search(opinf_model: opinf.models.ContinuousModel,
                                        x: np.ndarray, xdot: np.ndarray, xddot: np.ndarray,
                                        bcs : np.ndarray, times: np.ndarray , regularization_parameters_to_try:np.ndarray = np.logspace(-4,0,40)):

   print(f"Performing grid search")
   ## Store errors for different regularization parameters
   errors = np.zeros(len(regularization_parameters_to_try))

   # Create an extension of the time window to run ROMs into the future
   extend_window_ratio = 1
   times_extended = times*1
   dt = times[1] - times[0]
   n_steps = times.shape[0]
   for i in range(1,extend_window_ratio):
     time_window = times_extended[-1] + (times - times[0]) + dt
     times_extended = np.append(times_extended,time_window)
   assert(np.allclose(times_extended[0:times.size],times))

   # Loop over regularization parameters, fit, and test
   for counter,regularization_parameter in enumerate(regularization_parameters_to_try):
     opinf_model.set_solver(regularization_parameter)

     # Fit
     opinf_model.fit(states=x, ddts=xddot,inputs=bcs)

     n_cases = x.shape[-2]
     errors[counter] = 0.
     for i in range(0,n_cases):

         # Create wrapper for forward evaluation of the model
         if isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricOpInfModel):
           opInfForwardModel = normaopinf.opinf.models.LinearOpInfRom(   -opinf_model.get_stiffness_matrix(), opinf_model.get_exogenous_input_matrix())

         elif isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricQuadraticOpInfModel):
           opInfForwardModel = normaopinf.opinf.models.QuadraticOpInfRom( -opinf_model.get_stiffness_matrix(), opinf_model.get_exogenous_input_matrix(),-opinf_model.get_quadratic_stiffness_matrix(),opinf_model)

         elif isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricCubicOpInfModel):
           opInfForwardModel = normaopinf.opinf.models.CubicOpInfRom( -opinf_model.get_stiffness_matrix(), opinf_model.get_exogenous_input_matrix(),-opinf_model.get_quadratic_stiffness_matrix(),-opinf_model.get_cubic_stiffness_matrix(),opinf_model)
         else:
           print('Model type not found, exiting')
           sys.exit()

         def bc_hook(step):
           step_to_get = min(step,bcs.shape[-1] - 1)
           return bcs[...,i,step_to_get]

         # Test forward simulation
         test_states = opInfForwardModel.advance_n_steps_newmark( x[...,i,0], xdot[...,i,0], xddot[...,i,0], dt[i],int( n_steps * extend_window_ratio) ,bc_hook)

         # Check if we blew up
         if (np.any(np.isnan(test_states)) or  np.any(np.abs(test_states) > 1e5)):
             print('Dedected NaN in solution')
             errors[counter] += 1e10
         else:
             local_error = np.linalg.norm(test_states[:,0:times.shape[0]] - x[:,i,:]) / np.linalg.norm(x[:,i,:])
             errors[counter] += local_error

     print(f"Error: {errors[counter]/n_cases:.4e}, Regularization Parameter: {regularization_parameter:.4e}")
     counter += 1
   optimal_case = np.nanargmin(errors)
   optimal_regularization_parameter = regularization_parameters_to_try[optimal_case]
   best_error = np.nanmin(errors)
   print('Best regularization parameter = ' + str(optimal_regularization_parameter))
   print('Error = ' + str(best_error))
   #   if isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricOpInfModel) or isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricQuadraticOpInfModel):
   opinf_model.set_solver(optimal_regularization_parameter)
   opinf_model.fit(states=x, ddts=xddot,inputs=bcs)
   return opinf_model,optimal_regularization_parameter


def create_linear_opinf_rom(states,acceleration,times,velocity=None,bcs=None):
    if velocity is None:
      velocity = states*0.
    if bcs is None:
      bcs = np.zeros(states.shape[1])[None]

    opinf_model = opinf.models.ContinuousModel("AB",solver=l2solver)
    opinf_model = non_parametric_fit_with_grid_search(states,velocity,acceleration,bcs,times)
    return opinf_model


def get_bc_sidesets_by_type(input_yaml):
  disp_sidesets = []
  force_sidesets = []
  if 'boundary conditions' in input_yaml:
    bc_block = input_yaml['boundary conditions']
    for bc in bc_block:
      if 'Dirichlet' in bc:
        n_bcs = len(bc_block['Dirichlet'])
        for i in range(0,n_bcs):
          nodeset = bc_block['Dirichlet'][i]['node set']
          component = bc_block['Dirichlet'][i]['component']
          name = nodeset + '-' + component
          disp_sidesets.append(name)

      if 'Schwarz overlap' in bc:
        n_bcs = len(bc_block['Schwarz overlap'])
        for i in range(0,n_bcs):
          name = bc_block['Schwarz overlap'][i]['side set']
          disp_sidesets.append(name)

      if 'Schwarz DN nonoverlap' in bc:
        n_bcs = len(bc_block['Schwarz DN nonoverlap'])
        for i in range(0,n_bcs):
          bc_entry = bc_block['Schwarz DN nonoverlap'][i]
          name = bc_entry['side set']
          if 'default BC type' not in bc_entry:
            raise ValueError('Schwarz DN nonoverlap boundary condition for side set ' + name +
                             ' must specify "default BC type" (Dirichlet or Neumann).')
          default_bc_type = bc_entry['default BC type']
          if default_bc_type == 'Neumann':
            force_sidesets.append(name)
          else:
            disp_sidesets.append(name)
    print('Found displacement sidesets: ' + str(disp_sidesets))
    print('Found force sidesets: ' + str(force_sidesets))
  return disp_sidesets, force_sidesets


def get_bc_sidesets(input_yaml):
  disp_sidesets, force_sidesets = get_bc_sidesets_by_type(input_yaml)
  sidesets = disp_sidesets + force_sidesets
  return sidesets


def validate_exact_neumann_training_deck(input_yaml):
  """Restrict targets to the one force that is explicitly subtracted."""
  bcs = input_yaml.get('boundary conditions', {})
  if set(bcs) != {'Schwarz DN nonoverlap'}:
    raise ValueError('Exact Neumann training permits only one Schwarz DN boundary, no additional external loads')
  entries = bcs['Schwarz DN nonoverlap']
  if (len(entries) != 1 or entries[0].get('default BC type') != 'Neumann'
      or entries[0].get('matching') != 'displacement'
      or entries[0].get('swap BC types', False)):
    raise ValueError('Exact Neumann training requires fixed Neumann role and displacement matching')
  if any(key in input_yaml for key in ('body force', 'body forces', 'gravity')):
    raise ValueError('Exact Neumann training does not support body forces')


def get_processed_snapshots(opinf_settings):

  # Check that settings are valid
  check_valid_settings_for_getting_snapshots(opinf_settings)

  n_training_cases = len(opinf_settings['training-data-directories'])

  input_yaml = normaopinf.parser.open_yaml(opinf_settings['fom-yaml-file'])
  base_name = opinf_settings['fom-yaml-file'].split('/')[-1].split('.')[0]

  # Load in snapshots
  displacement_snapshots = None
  velocity_snapshots = None
  acceleration_snapshots = None
  times = None
  exact_neumann = opinf_settings.get('neumann-forcing') == 'exact-projection'
  applied_neumann_forces = []
  if exact_neumann:
    validate_exact_neumann_training_deck(input_yaml)
  for i in range(n_training_cases):
    cur_dir = opinf_settings['training-data-directories'][i]

    if exact_neumann:
      fields, times_in, free_dofs = normaopinf.readers.load_exact_neumann_snapshots(
        cur_dir, base_name, opinf_settings['training-skip-steps'])
      displacement_snapshots_in = fields['disp']
      velocity_snapshots_in = fields['velo']
      acceleration_snapshots_in = fields['acce']
      force_in = fields['applied-neumann-force']
    else:
      displacement_snapshots_in, times_in = normaopinf.readers.load_displacement_csv_files(
        solution_directory=cur_dir,
        base_name=base_name,
        skip_files=opinf_settings['training-skip-steps'],
      )
      velocity_snapshots_in, _ = normaopinf.readers.load_velocity_csv_files(
        solution_directory=cur_dir,
        base_name=base_name,
        skip_files=opinf_settings['training-skip-steps'],
      )
      acceleration_snapshots_in,_ = normaopinf.readers.load_acceleration_csv_files(
        solution_directory=cur_dir,
        base_name=base_name,
        skip_files=opinf_settings['training-skip-steps'],
      )

      free_dofs = normaopinf.readers.get_free_dofs(solution_directory=cur_dir, base_name=base_name)
    if i == 0:
      free_dofs_check = free_dofs.copy()
    else:
      assert np.allclose(free_dofs, free_dofs_check), \
        "Error, different solution directories have different free DOFs"

    # Truncate data to training size
    if opinf_settings['stop-training-time'] != 'end':
      stop_index = np.argmin(np.abs(times_in - float(opinf_settings['stop-training-time'])))
      print('Only training on the first ' + str(stop_index) + ' snapshots')

      displacement_snapshots_in = displacement_snapshots_in[...,0:stop_index]
      velocity_snapshots_in = velocity_snapshots_in[...,0:stop_index]
      acceleration_snapshots_in = acceleration_snapshots_in[...,0:stop_index]
      times_in = times_in[0:stop_index]

    if exact_neumann:
      applied_neumann_forces.append(force_in[..., :len(times_in)])
      if not np.all(free_dofs):
        raise ValueError('Exact Neumann training requires all ROM DOFs free')

    # Add extra axis to handle case where we have multiple training directories
    displacement_snapshots_in = displacement_snapshots_in[:,:,None,:]
    velocity_snapshots_in = velocity_snapshots_in[:,:,None,:]
    acceleration_snapshots_in = acceleration_snapshots_in[:,:,None,:]
    times_in = times_in[...,None]

    if i == 0:
      displacement_snapshots = displacement_snapshots_in.copy()
      velocity_snapshots = velocity_snapshots_in.copy()
      acceleration_snapshots = acceleration_snapshots_in.copy()
      times = times_in.copy()
    else:
      displacement_snapshots = np.append(displacement_snapshots, displacement_snapshots_in, axis=2)
      velocity_snapshots = np.append(velocity_snapshots, velocity_snapshots_in, axis=2)
      acceleration_snapshots = np.append(acceleration_snapshots, acceleration_snapshots_in, axis=2)
      times = np.append(times, times_in, axis=1)

  # Get sideset snapshots
  disp_sidesets, force_sidesets = get_bc_sidesets_by_type(input_yaml)
  if len(disp_sidesets) > 0:

    sideset_snapshots = None
    for i in range(n_training_cases):
      cur_dir = opinf_settings['training-data-directories'][i]

      sideset_snapshots_in = normaopinf.readers.load_sideset_displacement_csv_files(
        solution_directory=cur_dir,
        sidesets=disp_sidesets,
        base_name=base_name,
        skip_files=opinf_settings['training-skip-steps'],
      )
      if opinf_settings['stop-training-time'] != 'end':
        for sideset in disp_sidesets:
          sideset_snapshots_in[sideset] = sideset_snapshots_in[sideset][...,0:stop_index]

      # Add extra axis to handle case where we have multiple training directories
      for sideset in disp_sidesets:
        sideset_snapshots_in[sideset] = sideset_snapshots_in[sideset][:,:,None,:]

      # Collect
      if i == 0:
        sideset_snapshots = deepcopy(sideset_snapshots_in)
      else:
        for sideset in disp_sidesets:
          sideset_snapshots[sideset] = np.append(sideset_snapshots[sideset], sideset_snapshots_in[sideset], axis=2)

  else:
      sideset_snapshots = {}

  # Get sideset force snapshots (required for non-overlapping Schwarz)
  sideset_force_snapshots = {}
  if exact_neumann:
    if disp_sidesets or len(force_sidesets) != 1:
      raise ValueError('Exact Neumann training requires one Neumann Schwarz sideset and no Dirichlet sidesets')
  if len(force_sidesets) > 0 and not exact_neumann:
    for i in range(n_training_cases):
      cur_dir = opinf_settings['training-data-directories'][i]

      # look for force snapshots
      sideset_force_in = normaopinf.readers.load_sideset_force_csv_files(
        solution_directory=cur_dir,
        sidesets=force_sidesets,
        base_name=base_name,
        skip_files=opinf_settings['training-skip-steps'],
      )
      if len(sideset_force_in) == 0:
        continue
      if opinf_settings['stop-training-time'] != 'end':
        for sideset in sideset_force_in.keys():
          sideset_force_in[sideset] = sideset_force_in[sideset][...,0:stop_index]

      # Add extra axis to handle case where we have multiple training directories
      for sideset in sideset_force_in.keys():
        sideset_force_in[sideset] = sideset_force_in[sideset][:,:,None,:]

      # concatenate force snapshots
      if len(sideset_force_snapshots) == 0:
        sideset_force_snapshots = deepcopy(sideset_force_in)
      else:
        for sideset in sideset_force_snapshots.keys():
          if sideset not in sideset_force_in:
            raise ValueError('Missing force snapshots for sideset ' + sideset)
          sideset_force_snapshots[sideset] = np.append(
            sideset_force_snapshots[sideset], sideset_force_in[sideset], axis=2
          )

  # Set values = 0 if DOFs are fixed
  displacement_snapshots[free_dofs[:,:]==False] = 0.
  velocity_snapshots[free_dofs[:,:]==False] = 0.
  acceleration_snapshots[free_dofs[:,:]==False] = 0.

  snapshots_dict = {}
  snapshots_dict['displacement'] = displacement_snapshots
  snapshots_dict['velocity'] = velocity_snapshots
  snapshots_dict['acceleration'] = acceleration_snapshots
  snapshots_dict['sidesets'] = sideset_snapshots
  snapshots_dict['sideset_forces'] = sideset_force_snapshots
  snapshots_dict['free_dofs'] = free_dofs
  snapshots_dict['times'] = times
  if exact_neumann:
    snapshots_dict['applied_neumann_force'] = np.stack(applied_neumann_forces, axis=2)
  if "mass-file" in opinf_settings:
    mass_path = opinf_settings["mass-file"]
    if str(mass_path).lower().endswith(".npz"):
      snapshots_dict["mass_matrix"] = normaopinf.readers.read_mass_matrix_npz(mass_path)
    elif str(mass_path).lower().endswith((".mm", ".mtx")):
      from scipy.io import mmread
      snapshots_dict["mass_matrix"] = sparse.csc_matrix(mmread(mass_path))
    else:
      raise ValueError("mass-file must be a SciPy sparse NPZ or Matrix Market file")


  return snapshots_dict


def convert_nodesets_to_sidesets(snapshots_dict,nodesets,sidesets):

  for i,nodeset in enumerate(nodesets):
    sideset = sidesets[i]
    data = np.append(snapshots_dict['sidesets'][nodeset + '-x'], snapshots_dict['sidesets'][nodeset + '-y'], axis=0)
    data = np.append(data, snapshots_dict['sidesets'][nodeset + '-z'], axis=0)
    snapshots_dict['sidesets'][sideset] = data
    snapshots_dict['sidesets'].pop(nodeset + '-x', None)
    snapshots_dict['sidesets'].pop(nodeset + '-y', None)
    snapshots_dict['sidesets'].pop(nodeset + '-z', None)
    print('Succesfully converted ' + sideset + ' from nodesets to a sideset')

  return snapshots_dict


def build_sideset_reduced_snapshots(sideset_snapshots, opinf_settings):
    sidesets = list(sideset_snapshots.keys())
    reduced_sideset_snapshots = {}
    ss_tspace = {}
    ss_tspace_energy = {}
    reduced_stacked_sideset_snapshots = None

    if len(sidesets) == 0:
        return reduced_sideset_snapshots, ss_tspace, ss_tspace_energy, reduced_stacked_sideset_snapshots

    if opinf_settings['boundary-truncation-type'] == "energy":
        my_boundary_truncater = romtools.vector_space.utils.EnergyBasedTruncater(opinf_settings['boundary-truncation-value'])
    elif opinf_settings['boundary-truncation-type'] == "size":
        my_boundary_truncater = romtools.vector_space.utils.BasisSizeTruncater(opinf_settings['boundary-truncation-value'])
    else:
        print("Truncater " + opinf_settings['boundary-truncation-type'] + " not supported")

    for sideset in sidesets:
        snapshot_shape = np.shape(sideset_snapshots[sideset])
        reshaped_snapshots = np.reshape(
            sideset_snapshots[sideset], (snapshot_shape[0], snapshot_shape[1], snapshot_shape[2] * snapshot_shape[3])
        )
        ss_tspace_energy[sideset] = np.zeros(0)

        if sideset_snapshots[sideset].shape[0] == 1 or opinf_settings['trial-space-splitting-type'] == 'combined':
            ss_tspace[sideset] = romtools.VectorSpaceFromPOD(
                snapshots=reshaped_snapshots,
                truncater=my_boundary_truncater,
                shifter=None,
                orthogonalizer=romtools.vector_space.utils.EuclideanL2Orthogonalizer(),
                scaler=romtools.vector_space.utils.NoOpScaler()
            )
            ss_tspace_energy[sideset] = np.append(ss_tspace_energy[sideset], my_boundary_truncater.get_energy())
        else:
            comp_trial_space = []
            for i in range(0, 3):
                tspace = romtools.VectorSpaceFromPOD(
                    snapshots=reshaped_snapshots[i:i+1],
                    truncater=my_boundary_truncater,
                    shifter=None,
                    orthogonalizer=romtools.vector_space.utils.EuclideanL2Orthogonalizer(),
                    scaler=romtools.vector_space.utils.NoOpScaler()
                )
                comp_trial_space.append(tspace)
                ss_tspace_energy[sideset] = np.append(ss_tspace_energy[sideset], my_boundary_truncater.get_energy())
            ss_tspace[sideset] = romtools.CompositeVectorSpace(comp_trial_space)

        reduced_sideset_snapshots[sideset] = romtools.rom.optimal_l2_projection(reshaped_snapshots, ss_tspace[sideset])
        reduced_sideset_snapshots[sideset] = np.reshape(
            reduced_sideset_snapshots[sideset],
            (reduced_sideset_snapshots[sideset].shape[0], snapshot_shape[2], snapshot_shape[3])
        )

    for sideset in sidesets:
        if reduced_stacked_sideset_snapshots is None:
            reduced_stacked_sideset_snapshots = reduced_sideset_snapshots[sideset] * 1.
        else:
            reduced_stacked_sideset_snapshots = np.append(
                reduced_stacked_sideset_snapshots, reduced_sideset_snapshots[sideset], axis=0
            )

    return reduced_sideset_snapshots, ss_tspace, ss_tspace_energy, reduced_stacked_sideset_snapshots


def compute_sideset_rms_scales(sideset_snapshots):
    scales = {}
    for sideset, snaps in sideset_snapshots.items():
        rms = np.sqrt(np.mean(np.square(snaps)))
        max_abs = np.max(np.abs(snaps)) if snaps.size > 0 else 0.0
        floor = 1.0e-12 * max(1.0, max_abs)
        if rms <= floor:
            scales[sideset] = 1.0
        else:
            scales[sideset] = 1.0 / rms
    return scales


def apply_sideset_scales(sideset_snapshots, scales):
    scaled = {}
    for sideset, snaps in sideset_snapshots.items():
        scale = scales.get(sideset, 1.0)
        scaled[sideset] = scale * snaps
    return scaled

def make_opinf_model(opinf_settings):

  # Check that settings are valid
  check_valid_settings(opinf_settings)
  # Load snapshots
  snapshots_dict = get_processed_snapshots(opinf_settings)
  # Create the model
  make_opinf_model_from_snapshots_dict(snapshots_dict, opinf_settings)


def make_opinf_model_from_snapshots_dict(snapshots_dict, opinf_settings):
    print(BOLD_BLUE + '===== OpInf configuration ===')
    for key in list(opinf_settings.keys()):
      print(key + ':',opinf_settings[key])
    print('=============================' + RESET)
    #print(opinf_settings)
    # Check that settings are valid
    check_valid_settings(opinf_settings)

    n_training_cases = len(opinf_settings['training-data-directories'])

    displacement_snapshots = snapshots_dict['displacement']
    velocity_snapshots = snapshots_dict['velocity']
    acceleration_snapshots = snapshots_dict['acceleration']
    free_dofs = snapshots_dict['free_dofs']
    times = snapshots_dict['times']

    #Get sideset snapshots
    input_yaml = normaopinf.parser.open_yaml(opinf_settings['fom-yaml-file'])
    sideset_snapshots = snapshots_dict['sidesets']
    sidesets = list(sideset_snapshots.keys())#get_bc_sidesets(input_yaml)
    sideset_force_snapshots = snapshots_dict.get('sideset_forces', {})
    force_sidesets = list(sideset_force_snapshots.keys())
    exact_neumann = opinf_settings['neumann-forcing'] == 'exact-projection'
    if exact_neumann and (sidesets or force_sidesets):
        raise ValueError('Exact Neumann training must not include learned boundary inputs')

    input_scale_type = opinf_settings.get('input-scale', 'none')
    disp_input_scales = {}
    force_input_scales = {}
    if input_scale_type == 'rms':
        disp_input_scales = compute_sideset_rms_scales(sideset_snapshots)
        force_input_scales = compute_sideset_rms_scales(sideset_force_snapshots)
        sideset_snapshots = apply_sideset_scales(sideset_snapshots, disp_input_scales)
        sideset_force_snapshots = apply_sideset_scales(sideset_force_snapshots, force_input_scales)
        print(BOLD_BLUE + '===== Input scaling (RMS) ===')
        for sideset in sidesets:
            scale = disp_input_scales.get(sideset, 1.0)
            print(f'  displacement sideset {sideset}: scale = {scale:.6e}')
        for sideset in force_sidesets:
            scale = force_input_scales.get(sideset, 1.0)
            print(f'  force sideset {sideset}: scale = {scale:.6e}')
        print('=============================' + RESET)

    # Compute sideset trial spaces
    reduced_sideset_snapshots, ss_tspace, ss_tspace_energy, reduced_stacked_sideset_snapshots = \
        build_sideset_reduced_snapshots(sideset_snapshots, opinf_settings)

    reduced_sideset_force_snapshots, ss_force_tspace, ss_force_tspace_energy, reduced_stacked_force_snapshots = \
        build_sideset_reduced_snapshots(sideset_force_snapshots, opinf_settings)

    if reduced_stacked_sideset_snapshots is None:
        reduced_stacked_sideset_snapshots = reduced_stacked_force_snapshots
    elif reduced_stacked_force_snapshots is not None:
        reduced_stacked_sideset_snapshots = np.append(
            reduced_stacked_sideset_snapshots, reduced_stacked_force_snapshots, axis=0
        )

    if reduced_stacked_sideset_snapshots is None:
        reduced_stacked_sideset_snapshots = np.zeros((1,displacement_snapshots.shape[-2],displacement_snapshots.shape[-1]))

    # Create trial space for main DOFs
    if opinf_settings['truncation-type'] == "energy":
        my_truncater = romtools.vector_space.utils.EnergyBasedTruncater(opinf_settings['truncation-value'])
    elif opinf_settings['truncation-type'] == "size":
        my_truncater = romtools.vector_space.utils.BasisSizeTruncater(opinf_settings['truncation-value'])
    else:
        print("Truncater " + opinf_settings['boundary-truncation-type'] + " not supported")

    snapshot_shape = np.shape(displacement_snapshots)
    reshaped_snapshots = np.reshape(displacement_snapshots,(snapshot_shape[0],snapshot_shape[1],snapshot_shape[2]*snapshot_shape[3]) )
    mass_matrix = snapshots_dict.get("mass_matrix")
    mass_matrix_component_major = None
    if mass_matrix is not None:
        mass_matrix = sparse.csc_matrix(mass_matrix)
        mass_matrix_component_major = prepare_mass_matrix(
            mass_matrix, displacement_snapshots.shape[0], displacement_snapshots.shape[1])
        if not np.isfinite(mass_matrix_component_major.data).all():
            raise ValueError("Mass matrix contains non-finite values")

    tspace_energy = np.zeros(0)
    if opinf_settings['trial-space-splitting-type'] == "combined":
        if mass_matrix_component_major is not None:
            orthogonalizer = SparseMatrixWeightedL2Orthogonalizer(
                mass_matrix_component_major
            )
        else:
            orthogonalizer = romtools.vector_space.utils.EuclideanL2Orthogonalizer()

        trial_space = romtools.VectorSpaceFromPOD(snapshots=reshaped_snapshots,
                                              truncater=my_truncater,
                                              shifter = None,
                                              orthogonalizer=orthogonalizer,
                                              scaler = romtools.vector_space.utils.NoOpScaler())
        # Get associted energy criteria for reporting
        energy = my_truncater.get_energy()
        tspace_energy = np.append(tspace_energy,energy)

    elif opinf_settings['trial-space-splitting-type'] == 'split':
        trial_spaces = []
        mass_blocks = (component_mass_blocks(mass_matrix_component_major, displacement_snapshots.shape[1])
                       if mass_matrix_component_major is not None else None)
        for i in range(0,3):
            if mass_blocks is not None:
                orthogonalizer = SparseMatrixWeightedL2Orthogonalizer(mass_blocks[i])
            else:
                orthogonalizer = romtools.vector_space.utils.EuclideanL2Orthogonalizer()
            trial_space = romtools.VectorSpaceFromPOD(snapshots=reshaped_snapshots[i:i+1],
                                            truncater=my_truncater,
                                            shifter = None,
                                            orthogonalizer=orthogonalizer,
                                            scaler = romtools.vector_space.utils.NoOpScaler())
            trial_spaces.append(trial_space)
            # Get associted energy criteria if we truncated based on size
            if opinf_settings['truncation-type'] == "size":
                energy = my_truncater.get_energy()
                tspace_energy = np.append(tspace_energy,energy)

            # Get associted energy criteria for reporting
            energy = my_truncater.get_energy()
            tspace_energy = np.append(tspace_energy,energy)
        trial_space = romtools.CompositeVectorSpace(trial_spaces)
    else:
        print('trial-space-splitting-type not found')


    if mass_matrix_component_major is not None:
        basis = trial_space.get_basis()
        basis_matrix = basis.reshape(basis.shape[0] * basis.shape[1], basis.shape[2])
        gram = basis_matrix.T @ (mass_matrix_component_major @ basis_matrix)
        assert np.allclose(
            gram, np.eye(gram.shape[0]), rtol=1e-6, atol=1e-6
        ), "Trial-space basis is not mass-orthonormal"

    # Project snapshots to ROM space
    snapshot_shape = np.shape(displacement_snapshots)
    reshaped_snapshots = np.reshape(displacement_snapshots,(snapshot_shape[0],snapshot_shape[1],snapshot_shape[2]*snapshot_shape[3]) )



    if mass_matrix_component_major is not None:
        uhat = romtools.rom.optimal_l2_projection(
            reshaped_snapshots, trial_space, weighting_matrix=mass_matrix_component_major
        )
    else:
        uhat = romtools.rom.optimal_l2_projection(reshaped_snapshots, trial_space)
    uhat = np.reshape(uhat,(uhat.shape[0],snapshot_shape[2],snapshot_shape[3]))

    snapshot_shape = np.shape(velocity_snapshots)
    reshaped_snapshots = np.reshape(velocity_snapshots,(snapshot_shape[0],snapshot_shape[1],snapshot_shape[2]*snapshot_shape[3]) )
    if mass_matrix_component_major is not None:
        uhat_dots = romtools.rom.optimal_l2_projection(
            reshaped_snapshots, trial_space, weighting_matrix=mass_matrix_component_major
        )
    else:
        uhat_dots = romtools.rom.optimal_l2_projection(reshaped_snapshots, trial_space)
    uhat_dots = np.reshape(uhat_dots,(uhat_dots.shape[0],snapshot_shape[2],snapshot_shape[3]))

    if opinf_settings['acceleration-computation-type'] == 'acceleration-snapshots':
      snapshot_shape = np.shape(acceleration_snapshots)
      reshaped_snapshots = np.reshape(acceleration_snapshots,(snapshot_shape[0],snapshot_shape[1],snapshot_shape[2]*snapshot_shape[3]) )
      if mass_matrix_component_major is not None:
        uhat_ddots = romtools.rom.optimal_l2_projection(
            reshaped_snapshots, trial_space, weighting_matrix=mass_matrix_component_major
        )
      else:
        uhat_ddots = romtools.rom.optimal_l2_projection(reshaped_snapshots, trial_space)
      uhat_ddots = np.reshape(uhat_ddots,(uhat_ddots.shape[0],snapshot_shape[2],snapshot_shape[3]))

    elif opinf_settings['acceleration-computation-type'] == 'finite-difference':
      u_ddots = normaopinf.calculus.d2dx2(displacement_snapshots,times,method='2nd-order-uniform-dx')
      snapshot_shape = np.shape(u_ddots)
      reshaped_snapshots = np.reshape(u_ddots,(snapshot_shape[0],snapshot_shape[1],snapshot_shape[2]*snapshot_shape[3]) )
      if mass_matrix_component_major is not None:
        uhat_ddots = romtools.rom.optimal_l2_projection(
            reshaped_snapshots, trial_space, weighting_matrix=mass_matrix_component_major
        )
      else:
        uhat_ddots = romtools.rom.optimal_l2_projection(reshaped_snapshots, trial_space)
      uhat_ddots = np.reshape(uhat_ddots,(uhat_ddots.shape[0],snapshot_shape[2],snapshot_shape[3]))

    if exact_neumann:
        if 'applied_neumann_force' not in snapshots_dict:
            raise ValueError('Missing actual applied Neumann force snapshots')
        uhat_ddots = subtract_projected_neumann_force(
            uhat_ddots, trial_space.get_basis(), snapshots_dict['applied_neumann_force'],
            mass_matrix_component_major, free_dofs)
        print('Exact Neumann: subtracted projected physical force from acceleration targets')

    ####### POLYNOMIAL OPINF MODELS
    opinf_polynomial_models = ['linear','linear-symmetric','quadratic','cubic']
    if opinf_settings['model-type'] in opinf_polynomial_models:
        if opinf_settings['forcing'] == False:
          if opinf_settings['model-type'] == 'linear':
            #opinf_model = opinf.models.ContinuousModel("AB")
            opinf_model = opinf_models.ShaneNonParametricOpInfModel("AB")
          elif opinf_settings['model-type'] == 'linear-symmetric':
            #opinf_model = opinf.models.ContinuousModel("AB")
            opinf_model = opinf_models.AnthonyNonParametricOpInfModel()
          elif opinf_settings['model-type'] == 'quadratic':
            opinf_model = opinf_models.ShaneNonParametricQuadraticOpInfModel("AHB")
          elif opinf_settings['model-type'] == 'cubic':
            opinf_model = opinf_models.ShaneNonParametricCubicOpInfModel("AHGB")

          else:
            print("model type not found")
            sys.exit()
        else:
          if opinf_settings['model-type'] == 'linear':
            opinf_model = opinf_models.ShaneNonParametricOpInfModel("cAB")
          elif opinf_settings['model-type'] == 'linear-symmetric':
            opinf_model = opinf_models.AnthonyNonParametricOpInfModel()
          elif opinf_settings['model-type'] == 'quadratic':
            opinf_model = opinf_models.ShaneNonParametricOpInfModel("cAHB")
          elif opinf_settings['model-type'] == 'cubic':
            opinf_model = opinf_models.ShaneNonParametricCubicOpInfModel("cAHGB")

          else:
            print("model type not found")
            sys.exit()

        if isinstance(opinf_settings['regularization-parameter'],np.ndarray) or isinstance(opinf_settings['regularization-parameter'],list):
            opinf_model,regularization_parameter = non_parametric_fit_with_grid_search(opinf_model=opinf_model,x=uhat,xdot=uhat_dots,xddot=uhat_ddots,bcs = reduced_stacked_sideset_snapshots,times=times, regularization_parameters_to_try=opinf_settings['regularization-parameter'])
        elif opinf_settings['regularization-parameter'] == "automatic":
            opinf_model,regularization_parameter = non_parametric_fit_with_grid_search(opinf_model=opinf_model,x=uhat,xdot=uhat_dots,xddot=uhat_ddots,bcs = reduced_stacked_sideset_snapshots,times=times)
        elif isinstance(opinf_settings["regularization-parameter"], dict):
            opinf_model, regularization_parameter = multi_regselect(
                opinf_model=opinf_model,
                x=uhat,
                xdot=uhat_dots,
                xddot=uhat_ddots,
                bcs=reduced_stacked_sideset_snapshots,
                times=times,
                reg_candidates=opinf_settings["regularization-parameter"],
                forcing=opinf_settings["forcing"],
                model_type=opinf_settings["model-type"],
            )
        else:
           #l2solver = opinf.lstsq.L2Solver(regularizer=opinf_settings['regularization-parameter'])
           #opinf_model.fit(states=uhat, ddts=uhat_ddots,inputs=reduced_stacked_sideset_snapshots)
           opinf_model.set_solver(opinf_settings['regularization-parameter'])
           regularization_parameter = opinf_settings['regularization-parameter']
           print('here',np.shape(uhat_ddots))
           opinf_model.fit(states=uhat, ddts=uhat_ddots,inputs=reduced_stacked_sideset_snapshots)

        ## Now extract boundary operators and create dictionary to save
        Phi = trial_space.get_basis()
        nvars,n,k = np.shape(Phi)
        Phi = np.reshape(Phi,(nvars*n,k))
        print(BOLD_BLUE + '=========================')
        print('SUMMARY   ' )
        print(f'ROM basis size: {k}')
        print(f'Sideset info:')
        for sideset in sidesets:
          print(f'    Displacement sideset {sideset} basis size: {np.shape( ss_tspace[sideset].get_basis() )[-1]}')
        for sideset in force_sidesets:
          print(f'    Force sideset {sideset} basis size: {np.shape( ss_force_tspace[sideset].get_basis() )[-1]}')
        print('=========================' + RESET)
        K = opinf_model.get_stiffness_matrix()
        B = opinf_model.get_exogenous_input_matrix()

        col_start = 0
        sideset_operators = {}
        for sideset in sidesets:
          num_dofs = reduced_sideset_snapshots[sideset].shape[0]
          val = np.einsum('kr,vnr->vkn',B[:,col_start:col_start + num_dofs] , ss_tspace[sideset].get_basis() )
          shape2 = B[:,col_start:col_start + num_dofs] @ ss_tspace[sideset].get_basis()[0].transpose()
          sideset_operators["B_" + sideset] = val#
          col_start += num_dofs
        for sideset in force_sidesets:
          num_dofs = reduced_sideset_force_snapshots[sideset].shape[0]
          val = np.einsum('kr,vnr->vkn',B[:,col_start:col_start + num_dofs] , ss_force_tspace[sideset].get_basis() )
          shape2 = B[:,col_start:col_start + num_dofs] @ ss_force_tspace[sideset].get_basis()[0].transpose()
          sideset_operators["B_N_" + sideset] = val#
          col_start += num_dofs

        vals_to_save = sideset_operators
        for sideset in sidesets:
          vals_to_save[sideset + '-energy-cutoff'] = ss_tspace_energy[sideset]
          if input_scale_type == 'rms':
            vals_to_save["input-scale-B_" + sideset] = disp_input_scales.get(sideset, 1.0)
          if opinf_settings.get('save-sideset-bases', False):
            vals_to_save["basis-B_" + sideset] = ss_tspace[sideset].get_basis()
        for sideset in force_sidesets:
          vals_to_save[sideset + '-force-energy-cutoff'] = ss_force_tspace_energy[sideset]
          if input_scale_type == 'rms':
            vals_to_save["input-scale-B_N_" + sideset] = force_input_scales.get(sideset, 1.0)
          if opinf_settings.get('save-sideset-bases', False):
            vals_to_save["basis-B_N_" + sideset] = ss_force_tspace[sideset].get_basis()

        if isinstance(regularization_parameter, dict):
            for group, val in regularization_parameter.items():
                vals_to_save[f"regularization-parameter-{group}"] = val
        else:
            vals_to_save["regularization-parameter"] = regularization_parameter
        vals_to_save["basis"] = trial_space.get_basis()
        vals_to_save["K"] = K
        vals_to_save["energy-cutoff"] = tspace_energy
        # Do not save string types in npz (NPZ.jl cannot parse them)

        if isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricQuadraticOpInfModel):
          H = opinf_model.get_quadratic_stiffness_matrix()
          vals_to_save['H'] = H

        if isinstance(opinf_model,normaopinf.opinf.models.ShaneNonParametricCubicOpInfModel):
          H = opinf_model.get_quadratic_stiffness_matrix()
          vals_to_save['H'] = H
          G = opinf_model.get_cubic_stiffness_matrix()
          vals_to_save['G'] = G

        if opinf_settings['forcing'] == True:
            f = -opinf_model.c_.entries
        else:
            f = np.zeros(K.shape[0])

        vals_to_save["f"] = f
        np.savez(opinf_settings['model-name'],**vals_to_save)


    ####### NEURAL NETWORK OPINF MODELS
    opinf_neural_network_models = ['neural-network']

    # make output directory
    if opinf_settings['model-type'] in opinf_neural_network_models:
        output_dir = opinf_settings['neural-network-training-settings']['output-path']

        if os.path.isdir(output_dir):
          pass
        else:
          os.makedirs(output_dir)

        vals_to_save = {}
        vals_to_save["basis"] = trial_space.get_basis()
        np.savez(output_dir + '/nn-opinf-basis',**vals_to_save)
        for sideset in sidesets:
          basis = ss_tspace[sideset].get_basis()
          np.savez(output_dir + '/nn-opinf-basis-' + sideset,basis=basis)

        for ensemble_id in range(opinf_settings['ensemble-size']):
            train_model(opinf_settings,output_dir,ensemble_id,uhat,uhat_ddots,reduced_sideset_snapshots,initialization_model=None)
