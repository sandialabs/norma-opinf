import os
import numpy as np
from scipy import sparse


def read_mass_matrix_npz(path: str) -> sparse.csc_matrix:
    """Load a Norma full-order mass matrix from a SciPy sparse NPZ file.

    Norma writes the matrix in interleaved, node-major DOF ordering. This
    reader intentionally preserves that ordering; the OpInf workflow performs
    its ordering conversion once the number of snapshot variables and nodes is
    known.
    """
    mass_matrix = sparse.load_npz(path).tocsc(copy=False)
    if mass_matrix.shape[0] != mass_matrix.shape[1]:
        raise ValueError(
            f"Mass matrix must be square, got shape {mass_matrix.shape}"
        )
    if mass_matrix.shape[0] % 3 != 0:
        raise ValueError(
            "Mass matrix dimension must be divisible by three for x/y/z DOFs, "
            f"got shape {mass_matrix.shape}"
        )
    if not np.issubdtype(mass_matrix.dtype, np.number):
        raise ValueError(
            f"Mass matrix must contain numeric values, got {mass_matrix.dtype}"
        )
    if not np.all(np.isfinite(mass_matrix.data)):
        raise ValueError("Mass matrix contains non-finite values")

    mass_matrix.eliminate_zeros()
    mass_matrix.sort_indices()
    return mass_matrix


def get_timestamp_str(filename):
  # Naming convenction is 01-time-xxx.csv
  #Split at the ".csv" and grab bit before the .
  tmp = filename.split('.')[-2]
  # split at the dash and get final string
  tmp = tmp.split('-')
  time = tmp[-1]
  return time

def get_timestamp(filename):
  # Naming convenction is 01-time-xxx.csv
  #Split at the ".csv" and grab bit before the .
  tmp = filename.split('.')[-2]
  # split at the dash and get final string
  tmp = tmp.split('-')
  tmp = tmp[-1]
  time = int(tmp)
  return time

def _load_csv_files(field: str, solution_directory : str, base_name : str, skip_files=1,verbose=True, return_time = True) -> (np.ndarray,np.ndarray):
    '''
    Function to load displacement,velocity or acceleration values and put into snapshot tensor

    Args:
        field (string): disp, velo, or acce
        solution_directory (string): path to the directory where the .csv files are stored
        solution_id (int): domain ID for which to collect csv files
        skip_files (int): frequency at which to load the snapshots
        verbose (bool): bool on print statements
        return_time (bool): bool on if to return associated time stamps

   Returns:
        snapshots (np.ndarray): snapshot tensor of shape (3,n_nodes,n_snapshots)
    '''
    string_to_match = base_name + "-" + field + "-"
    list_of_files = [solution_directory +'/' + f for f in os.listdir(solution_directory) if (string_to_match in f)]
    list_of_files.sort(key=get_timestamp)

    string_to_match = base_name + "-time-"
    #string_to_match = "-" + str(solution_id) + "-time-"
    list_of_files.sort(key=get_timestamp)
    if verbose:
      print(r"Found " + str(len(list_of_files)) + " files for field: ", field)
    list_of_files = list_of_files[::skip_files]
    snapshots = None
    time_snapshots = np.zeros(0)
    for i,file in enumerate(list_of_files):
        sol = np.genfromtxt(file,delimiter=',')
        if snapshots is None:
            snapshots = sol.transpose()[...,None]
        else:
            snapshots = np.append(snapshots,sol.transpose()[...,None],axis=2)

        # if return associated time stamps
        if return_time:
          timestamp = get_timestamp_str(file)
          string_to_match =  base_name + "-time-" + str(timestamp) + '.csv'
          #string_to_match =  str(solution_id) + "-time-" + str(timestamp) + '.csv'
          list_of_files = [solution_directory +'/' + f for f in os.listdir(solution_directory) if string_to_match in f]
          assert len(list_of_files) == 1
          #file_start = file.split('/')[-1].split('-')[0]
          #time_filename = solution_directory +'/' + file_start + '-' + str(solution_id) + '-time-' + timestamp + '.' + file.split('.')[-1]
          time_filename = list_of_files[0]
          time = np.genfromtxt(time_filename)
          time_snapshots = np.append(time_snapshots,time)
    if verbose:
      print(r"Returning snapshots tensor of shape " + str(snapshots.shape))

    return snapshots,time_snapshots

def load_velocity_csv_files(solution_directory : str, base_name : str, skip_files=1,verbose=True, return_time = True) -> (np.ndarray,np.ndarray):
    '''
    Function to load displacement values and put into snapshot tensor

    Args:
        solution_directory (string): path to the directory where the .csv files are stored
        solution_id (int): domain ID for which to collect csv files
        skip_files (int): frequency at which to load the snapshots
        verbose (bool): bool on print statements
        return_time (bool): bool on if to return associated time stamps

   Returns:
        snapshots (np.ndarray): snapshot tensor of shape (3,n_nodes,n_snapshots)
    '''
    snapshots,time_snapshots = _load_csv_files('velo',solution_directory,base_name, skip_files,verbose,return_time)
    return snapshots,time_snapshots


def load_displacement_csv_files(solution_directory : str, base_name : str, skip_files=1,verbose=True, return_time = True) -> (np.ndarray,np.ndarray):
    '''
    Function to load displacement values and put into snapshot tensor

    Args:
        solution_directory (string): path to the directory where the .csv files are stored
        solution_id (int): domain ID for which to collect csv files
        skip_files (int): frequency at which to load the snapshots
        verbose (bool): bool on print statements
        return_time (bool): bool on if to return associated time stamps

   Returns:
        snapshots (np.ndarray): snapshot tensor of shape (3,n_nodes,n_snapshots)
    '''
    snapshots,time_snapshots = _load_csv_files('disp',solution_directory,base_name , skip_files,verbose,return_time)
    return snapshots,time_snapshots

def load_acceleration_csv_files(solution_directory : str, base_name : str, skip_files=1,verbose=True, return_time = True) -> (np.ndarray,np.ndarray):
    '''
    Function to load displacement values and put into snapshot tensor

    Args:
        solution_directory (string): path to the directory where the .csv files are stored
        solution_id (int): domain ID for which to collect csv files
        skip_files (int): frequency at which to load the snapshots
        verbose (bool): bool on print statements
        return_time (bool): bool on if to return associated time stamps

   Returns:
        snapshots (np.ndarray): snapshot tensor of shape (3,n_nodes,n_snapshots)
    '''
    snapshots,time_snapshots = _load_csv_files('acce',solution_directory,base_name , skip_files,verbose,return_time)
    return snapshots,time_snapshots


def load_sideset_displacement_csv_files(solution_directory: str, sidesets: list, base_name : str, skip_files=1,verbose=True) -> dict:
    '''
    Function to load displacement values on sidesets and put into snapshot tensor

    Args:
        solution_directory (string): path to the directory where the .csv files are stored
        sidesets (list): list containing names of sidesets (should be the same as in the yaml file)
        solution_id (int): domain ID for which to collect csv files
        skip_files (int): frequency at which to load the snapshots
        verbose (bool): bool on print statements
    Returns:
        sideset_snapshots (dict): dictionary containing sideset snapshots for each sideset
    '''
    sideset_snapshots = {}
    for sideset in sidesets:
        sideset_snapshots[sideset] = None
        string_to_match = base_name + "-" + sideset + "-disp-"
        #string_to_match = str(solution_id) + "-" + sideset + "-disp-"
        list_of_files = [solution_directory +'/' + f for f in os.listdir(solution_directory) if string_to_match in f]
        list_of_files.sort(key=get_timestamp)
        if verbose:
           print(r"Found " + str(len(list_of_files)) + " displacement files for sideset " + sideset)
        list_of_files = list_of_files[::skip_files]
        for file in list_of_files:
            sol = np.genfromtxt(file,delimiter=',')

            # Add axis if one dimensional
            if sol.ndim == 1:
              sol = sol[:,None]

            if sideset_snapshots[sideset] is None:
                sideset_snapshots[sideset] = sol.transpose()[...,None]
            else:
                sideset_snapshots[sideset] = np.append(sideset_snapshots[sideset],sol.transpose()[...,None],axis=2)
    if verbose:
        for sideset in sidesets:
            print(r"sideset " + sideset + " snapshots are of size " + str(sideset_snapshots[sideset].shape))

    return sideset_snapshots


def load_sideset_force_csv_files(solution_directory: str, sidesets: list, base_name : str, skip_files=1,verbose=True) -> dict:
    '''
    Function to load force values on sidesets and put into snapshot tensor

    Args:
        solution_directory (string): path to the directory where the .csv files are stored
        sidesets (list): list containing names of sidesets (should be the same as in the yaml file)
        base_name (string): base name of the solution files
        skip_files (int): frequency at which to load the snapshots
        verbose (bool): bool on print statements
    Returns:
        sideset_force_snapshots (dict): dictionary containing sideset force snapshots for each sideset
    '''
    sideset_force_snapshots = {}
    for sideset in sidesets:
        string_to_match = base_name + "-" + sideset + "-force-"
        list_of_files = [solution_directory +'/' + f for f in os.listdir(solution_directory) if string_to_match in f]
        list_of_files.sort(key=get_timestamp)
        if len(list_of_files) == 0:
            continue
        if verbose:
           print(r"Found " + str(len(list_of_files)) + " force files for sideset " + sideset)
        list_of_files = list_of_files[::skip_files]
        for file in list_of_files:
            sol = np.genfromtxt(file,delimiter=',')

            # Add axis if one dimensional
            if sol.ndim == 1:
              sol = sol[:,None]

            if sideset in sideset_force_snapshots:
                sideset_force_snapshots[sideset] = np.append(sideset_force_snapshots[sideset], sol.transpose()[...,None], axis=2)
            else:
                sideset_force_snapshots[sideset] = sol.transpose()[...,None]
    if verbose:
        for sideset in sideset_force_snapshots.keys():
            print(r"sideset " + sideset + " force snapshots are of size " + str(sideset_force_snapshots[sideset].shape))

    return sideset_force_snapshots


def get_free_dofs(solution_directory: str, base_name : str) -> np.ndarray:
    '''
    Function to load bool output stating if DOFs are free or fixed

    Args:
        snapshot_tensor (np.ndarray): snapshot tensor of shape (3,n_nodes,n_snapshots)
        solution_directory (string): path to the directory where the .csv files are stored
        solution_id (int): domain ID for which to collect csv files
    Returns:
        free_dofs (np.ndarray): matrix of shape (3,n_nodes). True means the dof is free
    '''
    #old_string_to_match = str(solution_id).zfill(2) + "-free_dofs-"
    #string_to_match = "-" + str(solution_id) + "-free_dofs-"
    string_to_match = base_name + "-free-dofs-"
    list_of_files = [solution_directory +'/' + f for f in os.listdir(solution_directory) if (string_to_match in f)]
    list_of_files.sort(key=get_timestamp)
    free_dofs = np.genfromtxt(list_of_files[0],dtype=bool)
    N = free_dofs.size
    N_by_three = int(N/3)
    free_dofs = np.reshape(free_dofs,(3,N_by_three),'F')
    return free_dofs


def load_exact_neumann_snapshots(solution_directory, base_name, skip_files=1):
    """Read all fields using a single strict, unsampled stop manifest."""
    if skip_files < 1:
        raise ValueError("training-skip-steps must be positive")
    names = os.listdir(solution_directory)

    def by_stop(field):
        prefix = base_name + "-" + field + "-"
        result = {}
        for name in names:
            if name.startswith(prefix) and name.endswith(".csv"):
                index = name[len(prefix):-4]
                if not index.isdigit():
                    continue
                stop = int(index)
                if stop in result:
                    raise ValueError(f"Duplicate {field} snapshot at stop {stop}")
                result[stop] = os.path.join(solution_directory, name)
        return result

    fields = {name: by_stop(name) for name in
              ("disp", "velo", "acce", "time", "applied-neumann-force", "free-dofs")}
    all_stops = sorted(fields["disp"])
    if not all_stops:
        raise ValueError("No displacement snapshots")
    for name, paths in fields.items():
        if sorted(paths) != all_stops:
            raise ValueError(f"{name} snapshots do not align with displacement in {solution_directory}")
    values = {name: [] for name in ("disp", "velo", "acce", "applied-neumann-force")}
    times, shape = [], None
    # Validate free DOFs at every stop, including unsampled ones.
    for stop in all_stops:
        mask = np.loadtxt(fields["free-dofs"][stop], dtype=str, ndmin=1).ravel()
        if not np.isin(np.char.lower(mask), ("true", "1")).all():
            raise ValueError("Exact Neumann training requires all ROM DOFs free at every stop")
    for stop in all_stops[::skip_files]:
        for name in values:
            data = np.loadtxt(fields[name][stop], delimiter=",", ndmin=2)
            if shape is None:
                shape = data.shape
            if data.shape != shape or data.shape[1] != 3 or not np.isfinite(data).all():
                raise ValueError(f"Invalid {name} snapshot at stop {stop}")
            values[name].append(data.T)
        mask = np.loadtxt(fields["free-dofs"][stop], dtype=str, ndmin=1).ravel()
        if mask.size != np.prod(shape):
            raise ValueError(f"Invalid free DOF count at stop {stop}")
        times.append(float(np.loadtxt(fields["time"][stop])))
    times = np.asarray(times)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Exact Neumann snapshot times must be finite and strictly increasing")
    return ({name: np.stack(data, axis=-1) for name, data in values.items()},
            times, np.ones((3, shape[0]), dtype=bool))


def load_applied_neumann_force_csv_files(solution_directory, base_name, skip_files=1):
    fields, times, _ = load_exact_neumann_snapshots(solution_directory, base_name, skip_files)
    return fields["applied-neumann-force"], times
