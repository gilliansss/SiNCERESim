import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from crosscorrelation import *
from tkinter import messagebox, ttk
import csv



# take the raw waveforms from singleneuron-2.py, doesnt include the filtering interpolation etc
from raw_waveform_generator import get_spike_waveform

spike_duration=0.002
grid_spacing_mm = 0.001
nerve_radius_mm = 0.4
axis_limit = 0.75

grid_size = 801
half_grid = 400
    
def simulate(positions, parameter, neu_parameter):
    Fs = parameter["Fs"]
    record_duration_s = parameter["t"]
    num_neurons = parameter["num_neurons"] 
    section_distance_mm = parameter["section_distance_mm"]
    noise_level = parameter["noise_level"]
    attenuation = parameter["attenuation"]
    num_electrodes = parameter["num_electrodes"] 
    
    amplitude = neu_parameter["amp"]
    velocity = neu_parameter["velocity"]
    rate = neu_parameter["rate"]
    
    spiketype = "Gaussian-modulated sine model"

    _, waveform = get_spike_waveform(Fs, spike_duration=spike_duration, kind=spiketype) 
    
    time_axis = int(record_duration_s * Fs) + 1 
    time = np.arange(time_axis) / Fs 
    
    rng = np.random.default_rng() 
    signals = noise_level * rng.standard_normal((2, num_electrodes, time_axis))
    axon_positions = [] 
    all_spikes=[]
    final_delay_samples = 0

    
    for neuronid in range(num_neurons):
        r, c = positions[neuronid]
        axon_x = (c - half_grid) * grid_spacing_mm
        axon_y = (r - half_grid) * grid_spacing_mm
        axon_position = np.array([axon_x, axon_y])
        axon_positions.append(axon_position)
    
        angles = np.arange(num_electrodes) * (2 * np.pi / num_electrodes)
        electrodes = nerve_radius_mm * np.column_stack((np.cos(angles), np.sin(angles)))
        
        distances = np.maximum(np.linalg.norm(electrodes - axon_position, axis=1), 0.01) 
        weights = 1.0 / (distances**attenuation) 
        weights /= np.max(weights)
        
        section_delay = int(round(((section_distance_mm / 1000) / velocity[neuronid]) * Fs))
        final_delay_samples = section_delay
        
        min_gap = 0.002
        window = record_duration_s
        n_spikes = round(rate[neuronid] * window) 
        
        spikes_filt = []
        attempts = 0
        max_attempts = 100 * n_spikes
        starts = []
        
        while len(spikes_filt) < n_spikes and attempts < max_attempts:
            spike_time = rng.uniform(0, record_duration_s)
            idx = np.searchsorted(spikes_filt, spike_time)
            ok = True
            if idx > 0 and spike_time - spikes_filt[idx-1] < min_gap: ok = False
            if idx < len(spikes_filt) and spikes_filt[idx] - spike_time < min_gap: ok = False
            if ok:
                spikes_filt.insert(idx, spike_time)
            attempts += 1
            
        spikes = np.array(spikes_filt)
        all_spikes.append(spikes)
        spike_samples = int(round(0.002 * Fs))
        
        for start_time in spikes:
            start_idx = int(round(start_time * Fs))
            starts.append([
                [start_idx, start_idx + spike_samples], 
                [start_idx + section_delay, start_idx + section_delay + spike_samples]
            ])  
        for time_pair in starts:
            for section in range(2):
                start, end = time_pair[section]
                if end > time_axis:
                    continue
                for electrode in range(num_electrodes):
                    signals[section, electrode, start:end] += (amplitude[neuronid] * weights[electrode] * waveform)

    return time, signals, axon_positions, electrodes, final_delay_samples, all_spikes


class CrossSectionWidget:
    def __init__(self, root):
        self.root = root
        self.root.title("Single-Axon Cross-Section Simulator")
        self.root.geometry("1300x1050")

        # 1. Simulation Variables (Global)
        self.Fs_var = tk.DoubleVar(value=30000)
        self.duration_var = tk.DoubleVar(value=10.0)
        self.num_neurons_var = tk.IntVar(value=1)
        self.noise_level_var= tk.DoubleVar(value=0.05)
        self.section_distance_var= tk.IntVar(value=2) #distance between proximal and distal section 2mm
        self.attenuation_var=tk.IntVar(value= 1)
        self.num_electrodes_var = tk.IntVar(value=4)
        self.correlate_amp_vel_var = tk.BooleanVar(value=False) 

        self._updating_link = False
        self.amp_vel_ratio = 40.0 #Correlation relationship v= 40 x A
        

        # 2. Neuron Variables (Lists to hold values for multiple neurons)
        self.amplitude_vars = []
        self.velocity_vars = []
        self.rate_vars = []

        self.rng = np.random.default_rng()
        self.current_positions = None
        self.all_runs_data = [] 

        # --- Simulation Frame ---
        sim_frame = tk.LabelFrame(root, text="Simulation Parameters", padx=5, pady=5)
        sim_frame.pack(padx=8, pady=5, fill="x")
        
        self.add_control(sim_frame, "Sampling Rate (Hz)", self.Fs_var, 1000, 50000, 1000, 0)
        self.add_control(sim_frame, "Record Duration (s)", self.duration_var, 1, 20, 1, 2)
        self.add_control(sim_frame, "Distance (mm)", self.section_distance_var,1,10, 1,4)
        self.add_control(sim_frame, "Num Electrodes", self.num_electrodes_var, 2, 16, 1, 6)
        self.add_control(sim_frame, "Attenuation Rate", self.attenuation_var, 1,5,1, 8)
        self.add_control(sim_frame, "Num Neurons", self.num_neurons_var, 1, 10, 1, 10)
        
        #Correlate Amplitude to Velocity
        tk.Checkbutton(
            sim_frame, 
            text="Correlate Amp to Vel", 
            variable=self.correlate_amp_vel_var,
            command=self._sync_all_neurons,
            font=("Arial", 8)

        ).grid(row=1, column=12, padx=10, sticky="w")

        #Neuron Frame
        neu_frame_container = tk.LabelFrame(root, text="Neuron Parameters")
        neu_frame_container.pack(padx=8, pady=5, fill="x")

        # Create a canvas and a horizontal scrollbar
        self.neu_canvas = tk.Canvas(neu_frame_container, height=70)
        h_scroll = tk.Scrollbar(neu_frame_container, orient="horizontal", command=self.neu_canvas.xview)
        
        # Create the actual frame that will hold the widgets
        self.neu_frame = tk.Frame(self.neu_canvas)

        # Put the frame inside the canvas
        self.neu_frame.bind(
            "<Configure>",
            lambda e: self.neu_canvas.configure(scrollregion=self.neu_canvas.bbox("all"))
        )
        self.neu_canvas.create_window((0, 0), window=self.neu_frame, anchor="nw")
        
        # Connect the scrollbar to the canvas
        self.neu_canvas.configure(xscrollcommand=h_scroll.set)
        
        # Pack them
        self.neu_canvas.pack(fill="x")
        h_scroll.pack(fill="x")
        
        #Crosscorrelation frame
        xcorr_frame = tk.LabelFrame(root, text="Cross-Correlation Parameters", padx=5, pady=5)
        xcorr_frame.pack(padx=8, pady=5, fill="x")

        self.xcorr_win_var = tk.DoubleVar(value=0.1) 
        self.xcorr_step_var = tk.DoubleVar(value=0.01) 
        self.xcorr_lag_var = tk.DoubleVar(value=0.002) 

        self.add_control(xcorr_frame, "Window Width (s)", self.xcorr_win_var, 0.001, 0.1, 0.01, 0)
        self.add_control(xcorr_frame, "Step Size (s)", self.xcorr_step_var, 0.0005, 0.05, 0.001, 2)
        self.add_control(xcorr_frame, "Max Lag (s)", self.xcorr_lag_var, 0.001, 0.05, 0.001, 4)
        self.velocity_mode_var = tk.BooleanVar(value=True)
        tk.Checkbutton(xcorr_frame, text="Velocity Mode", variable=self.velocity_mode_var).grid(
            row=1, column=6, padx=10, pady=5, sticky="w"
        )
        # --- Button Frame ---
        button_frame = tk.Frame(root)
        button_frame.pack(padx=8, pady=5)
        
        tk.Button(button_frame, text="Run (new random axon)", command=self.run).pack(side="left", padx=8)
        tk.Button(button_frame, text="Run (same axon)", command=self.run_same_axon).pack(side="left", padx=8)
        tk.Button(button_frame, text="Save CSV", command=self.save_csv).pack(side="left", padx=8)
        tk.Button(button_frame, text="Show Heatmap", command=self.show_heatmap).pack(side="left", padx=8)

        tk.Button(button_frame, text="Load Neurons CSV", command=self.load_neurons_csv).pack(side="left", padx=8)
        #Generate the graph 
        self.figure, axes = plt.subplot_mosaic(
            [["cross", "sig1"], 
             ["cross", "sig2"],
             ["cross", "raster"]],
            figsize=(14, 12), 
            layout="constrained",
            gridspec_kw={'width_ratios': [1, 3], 'height_ratios': [2, 2, 2]}
        )
        
        self.ax_grid = axes["cross"]
        self.ax_section1 = axes["sig1"]
        self.ax_section2 = axes["sig2"]
        self.ax_raster = axes["raster"]

        # Sync the time axis for all 3 right-side plots
        self.ax_section2.sharex(self.ax_section1)
        self.ax_raster.sharex(self.ax_section1)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        

        self.toolbar = NavigationToolbar2Tk(self.canvas, root)
        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.X)

        
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        #Initialize the Neuron Controls for the first time
        self.rebuild_neuron_controls()

        # Rebuild controls when Num Neurons changes
        self.num_neurons_var.trace_add("write", lambda *args: self.rebuild_neuron_controls())

        self.run()

    def _on_amp_change(self, index, *args):
        if not self.correlate_amp_vel_var.get() or self._updating_link:
            return
        self._updating_link = True
        try:
            amp = self.amplitude_vars[index].get()
            self.velocity_vars[index].set(amp * self.amp_vel_ratio)
        finally:
            self._updating_link = False

    def _on_vel_change(self, index, *args):
        if not self.correlate_amp_vel_var.get() or self._updating_link:
            return
        self._updating_link = True
        try:
            vel = self.velocity_vars[index].get()
            self.amplitude_vars[index].set(vel / self.amp_vel_ratio)
        finally:
            self._updating_link = False
    
    def _sync_all_neurons(self):
        if self.correlate_amp_vel_var.get():
            for i in range(len(self.amplitude_vars)):
                self._on_amp_change(i)

    def load_neurons_csv(self):
        filepath = tk.filedialog.askopenfilename(
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            title="Load Neuron Parameters"
        )
        
        if not filepath:
            return
            
        try:
            with open(filepath, mode='r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                
            if not rows:
                messagebox.showwarning("Empty CSV", "The selected CSV file is empty.")
                return
                
            # Check if the required columns exist
            required_cols = ['row', 'col', 'amp', 'velocity', 'rate']
            if not all(k in reader.fieldnames for k in required_cols):
                messagebox.showerror("Format Error", f"CSV must contain columns: {', '.join(required_cols)}")
                return
                
            num_neurons = len(rows)
            
            # 1. Update the GUI to have the exact number of neurons
            self.num_neurons_var.set(num_neurons)
            self.rebuild_neuron_controls() # This creates the new DoubleVar lists
            
            positions = []
            
            # 2. Inject the CSV values into the GUI variables
            for i, r in enumerate(rows):
                self.amplitude_vars[i].set(float(r['amp']))
                self.velocity_vars[i].set(float(r['velocity']))
                self.rate_vars[i].set(float(r['rate']))
                
                # Store the positions (row, col)
                positions.append((int(r['row']), int(r['col'])))
                
            # 3. Save positions so "Run (same axon)" uses them
            self.current_positions = positions
            
            messagebox.showinfo("Success", f"Loaded {num_neurons} neurons from CSV.\nClick 'Run (same axon)' to simulate them.")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV:\n{str(e)}")
            
    def rebuild_neuron_controls(self):
        # Clear existing widgets in the frame
        for widget in self.neu_frame.winfo_children():
            widget.destroy()
            
        # Clear old variables
        self.amplitude_vars.clear()
        self.velocity_vars.clear()
        self.rate_vars.clear()


        num_neurons = self.num_neurons_var.get()

        # Create widgets for each neuron
        for i in range(num_neurons):
            self.amplitude_vars.append(tk.DoubleVar(value=1.0))
            self.velocity_vars.append(tk.DoubleVar(value=40.0))
            self.rate_vars.append(tk.DoubleVar(value=100))

            self.amplitude_vars[i].trace_add("write", lambda *args, idx=i: self._on_amp_change(idx, *args))
            self.velocity_vars[i].trace_add("write", lambda *args, idx=i: self._on_vel_change(idx, *args))

            col = i * 3 # Offset columns for each neuron
            
            # Neuron Label
            tk.Label(self.neu_frame, text=f"Neuron {i+1}", font=("Arial", 10, "bold")).grid(
                row=0, column=col, columnspan=2, pady=(5, 0)
            )

            # Add controls for this neuron
            self.add_control(self.neu_frame, "Amplitude (µV)", self.amplitude_vars[i], 0.1, 5, 0.1, col, row=1)
            self.add_control(self.neu_frame, "Velocity (m/s)", self.velocity_vars[i], -120, 120, 1, col+1, row=1)
            self.add_control(self.neu_frame, "Firing Rate (Hz)", self.rate_vars[i], 1, 120, 1, col+2, row=1)

    def add_control(self, parent, label, variable, low, high, step, column, row=0):
        tk.Label(parent, text=label).grid(row=row, column=column, padx=4, sticky="w")
        tk.Spinbox(
            parent,
            textvariable=variable,
            from_=low,
            to=high,
            increment=step,
            width=9,
        ).grid(row=row + 1, column=column, padx=3, sticky="w", pady=(0, 5))
    

    def show_heatmap(self):
        if not self.all_runs_data:
            messagebox.showwarning("No Data", "Run a simulation first!")
            return

        try:
            # grab data from the latest run
            time, signals, axons = self.all_runs_data[-1]
            Fs = self.Fs_var.get()
            distance_mm = self.section_distance_var.get()

            win_width = self.xcorr_win_var.get()
            step_size = self.xcorr_step_var.get()
            max_lag = self.xcorr_lag_var.get()
            
            # get num electrodes from GUI
            num_electrodes = self.num_electrodes_var.get()

            # create popup window for heatmaps
            top = tk.Toplevel(self.root)
            top.title("Cross-Correlation Heatmaps (All Electrodes)")
            top.geometry("1200x700")
            
            # make tabs for each graph
            notebook = ttk.Notebook(top)
            notebook.pack(fill="both", expand=True)

            # loop through all electrodes
            for e in range(num_electrodes):
                sig1 = signals[0, e, :] # proximal signal for this electrode
                sig2 = signals[1, e, :] # distal signal for this electrode

                # run cross correlation math
                fig = compute_and_plot_heatmap(
                    sig1, sig2, Fs, distance_mm, 
                    window_width_s=win_width, 
                    step_size_s=step_size, 
                    range_lags_s=max_lag,
                    velocity_mode=self.velocity_mode_var.get() # pass velocity checkbox state
                )

                if fig is not None:
                    # add tab and draw graph
                    tab = ttk.Frame(notebook)
                    notebook.add(tab, text=f"Electrode {e + 1}")
                    
                    canvas = FigureCanvasTkAgg(fig, master=tab)
                    canvas.draw()
                    canvas.get_tk_widget().pack(fill="both", expand=True)

            # force window to front (macos fix)
            top.lift()
            top.focus_force()
            top.attributes('-topmost', True)
            top.after_idle(top.attributes, '-topmost', False)
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Heatmap Error", f"An error occurred:\n{str(e)}")

    def save_csv(self):
        filepath = tk.filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            title="Save Simulation Data"
        )
        
        if not filepath:
            return
        
        num_electrodes = self.num_electrodes_var.get()
        
        all_data_rows = []
        
        # Loop through every run and format it
        for run_idx, (time, signals, axons) in enumerate(self.all_runs_data, start=1):
            pos_str = " | ".join([f"[{p[0]:.2f}, {p[1]:.2f}]" for p in axons])
            # Create a column for the run number
            run_col = np.full_like(time, run_idx)
            pos_col = np.full(time.shape, pos_str, dtype=object)
            
            # Stack time, run number, and all 8 electrode signals
            signal_cols = []
            for section in range(2):
                for e in range(num_electrodes):
                    signal_cols.append(signals[section, e])
            
            # Stack them all together (run, time, pos, then all signals)
            run_data = np.column_stack([run_col, time, pos_col] + signal_cols)
            all_data_rows.append(run_data)

        # Stack all the runs vertically into one big array
        final_data = np.vstack(all_data_rows)

        # Dynamically build the header
        header = ["Run", "Time(s)", "Axon_Position(x,y)"]
        for section in range(2):
            for e in range(num_electrodes):
                header.append(f"Sec{section+1}_E{e+1}")
        header_str = ",".join(header)

        # Dynamically build the format string (%d, %f, %s, then %f for all signals)
        fmt_list = ['%d', '%.6f', '%s'] + ['%.6f'] * (2 * num_electrodes)
        
        np.savetxt(filepath, final_data, delimiter=",", header=header_str, comments='', fmt=fmt_list)

    
        
    # To prevent the axon to be plotted outside nerve
    def get_valid_positions(self, num_neurons):
        valid_positions = []

        for r in range(grid_size):
            for c in range(grid_size):
                x = (c - half_grid) * grid_spacing_mm
                y = (r - half_grid) * grid_spacing_mm

                if np.hypot(x, y) <= nerve_radius_mm:
                    valid_positions.append((r, c))

        if num_neurons > len(valid_positions):
            raise ValueError(
                "Error"
            )

        chosen_indices = self.rng.choice(
            len(valid_positions),
            size=num_neurons,
            replace=False
        )

        return [valid_positions[index] for index in chosen_indices]

    # pick random grid
    def run(self, positions=None):
        num_neurons = self.num_neurons_var.get()
        
        # If no positions are passed in, generate new random ones
        if positions is None:
            positions = self.get_valid_positions(num_neurons)

            
        # Save the positions so the "Same Axon" button can reuse them
        self.current_positions = positions
    

        param = {
        "Fs": self.Fs_var.get(),
        "t": self.duration_var.get(),
        "num_neurons": self.num_neurons_var.get(),
        "attenuation":self.attenuation_var.get(),
        "section_distance_mm":self.section_distance_var.get(),
        "noise_level": self.noise_level_var.get(),
        "num_electrodes": self.num_electrodes_var.get()}

        neu_param = {
            "amp": [var.get() for var in self.amplitude_vars],
            "velocity": [var.get() for var in self.velocity_vars],
            "rate": [var.get() for var in self.rate_vars],
        }

        # run simulation with current values
        time, signals, axons, electrodes, delay, all_spikes = simulate(
            positions=positions, 
            parameter=param, 
            neu_parameter=neu_param
            )
        self.all_runs_data.append((time.copy(), signals.copy(), axons.copy()))

        self.ax_grid.clear()
        self.ax_section1.clear()
        self.ax_section2.clear()
        self.ax_raster.clear()

        # draw the 17x17 position grid.
        for i in range(0,grid_size,50):
            p = (i - half_grid) * grid_spacing_mm
            self.ax_grid.axvline(p, color="lightgray", linewidth=0.7)
            self.ax_grid.axhline(p, color="lightgray", linewidth=0.7)

        # nerve outline
        self.ax_grid.add_patch(
            Circle((0.0, 0.0), nerve_radius_mm,
                facecolor="none", edgecolor="#a33",
                linewidth=1.2, zorder=1,))
            
        # electrode color
        num_electrodes = self.num_electrodes_var.get()
        
        # Generate a dynamic color list (using matplotlib's tab20 for up to 20 colors)
        cmap = plt.get_cmap('tab20')
        colors = [cmap(i) for i in range(num_electrodes)]

        section_axes = [self.ax_section1, self.ax_section2]

        num_electrodes = self.num_electrodes_var.get()
        for i, (px, py) in enumerate(electrodes):
            self.ax_grid.plot(
                px, py, "s", ms=6,
                mfc="tab:blue", mec="#1a365d", mew=0.8, zorder=3,)

            # electrode label
            r = np.hypot(px, py)
            lx = px + px / r * 0.18
            ly = py + py / r * 0.18
            self.ax_grid.text(
                lx, ly, f"E{i + 1}",
                ha="center", va="center",
                fontsize=5, color="#1a365d",)

        # axon plot
        for axon_pos in axons:
            self.ax_grid.plot(axon_pos[0], axon_pos[1], "o", ms=3, color="#a33", zorder=4)
            

        # axon plot
        for axon_pos in axons:
            self.ax_grid.plot(axon_pos[0], axon_pos[1], "o", ms=3, color="#a33", zorder=4)
        # plot
        self.ax_grid.set_aspect("equal")
        self.ax_grid.set_xlim(-axis_limit, axis_limit)
        self.ax_grid.set_ylim(-axis_limit, axis_limit)
        self.ax_grid.set_xticks(np.arange(-0.4, 0.41, 0.1))
        self.ax_grid.set_yticks(np.arange(-0.4, 0.41, 0.1))
        self.ax_grid.tick_params(axis="x", labelsize=2, pad=1)
        self.ax_grid.tick_params(axis="y", labelsize=2, pad=1)
        self.ax_grid.set_xlabel("x (mm)", size=4)
        self.ax_grid.set_ylabel("y (mm)", size=4)
        self.ax_grid.set_title("Nerve cross-section", size=6)

    
        section_axes = [self.ax_section1, self.ax_section2]

        # electrode plot
        for section, ax in enumerate(section_axes):
            for electrode in range(num_electrodes):
                ax.plot(
                    time,
                    signals[section, electrode],
                    color=colors[electrode],
                    linewidth=0.8,
                    label=f"E{electrode + 1}",)

            ax.set_ylabel("Signal (µV)", size=5)
            ax.set_title(f"Cross-section {section + 1}", size=6)
            ax.tick_params(axis='both', which='major', labelsize=6)
            ax.grid(True, color="0.92", linewidth=0.5)
            ax.axhline(0, color="0.75", linewidth=0.5)
            ax.legend(loc="upper right", ncol=4, framealpha=0.9, fontsize=4, handlelength=1.0, columnspacing=0.8,
                borderpad=0.3, labelspacing=0.3)

        self.ax_section2.set_xlabel("Time", size=6)

        #Raster Plot
        for i, spikes in enumerate(all_spikes):
            # Plot a horizontal row of dots for each neuron (i+1 is the y-value)
            self.ax_raster.plot(spikes, np.full_like(spikes, i + 1), 'k.', markersize=1)

        self.ax_raster.set_ylabel("Neuron #", size=4)
        self.ax_raster.set_yticks(range(1, len(all_spikes) + 1))
        self.ax_raster.set_ylim(0.5, len(all_spikes) + 0.5)
        self.ax_raster.set_xlabel("Time (s)", size=6)
        self.ax_raster.set_title("Spike Raster", size=6)
        self.ax_raster.tick_params(axis='both', which='major', labelsize=5)
        self.ax_raster.grid(True, color="0.92", linewidth=0.5)

        # Get Fs to calculate the delay in milliseconds
        Fs = self.Fs_var.get()
        num_neurons = self.num_neurons_var.get()
        
        if num_neurons == 1:
            pos_str = f"row {positions[0][0] + 1}, col {positions[0][1] + 1}"
        else:
            pos_str = f"{num_neurons} axons"

        self.root.title(
            f"Single-Axon Cross-Section Simulator  |  "
            f"{pos_str}  |  "
            f"section delay {(delay / Fs) * 1000:.3f} ms")
        
        self.canvas.draw()

    def run_same_axon(self):          
        if self.current_positions is not None:
            self.run(positions=self.current_positions)
        else:
            self.run()


if __name__ == "__main__":
    root = tk.Tk()
    app = CrossSectionWidget(root)
    root.mainloop()
