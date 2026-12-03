//! Training on the GPU through wgpu (Vulkan on the Orin and Linux, DX12 or
//! Vulkan on Windows, Metal on macOS): PCSNN_DEVICE=gpu, in a build with
//! `--features gpu`. The steps are in gpu.wgsl.
//!
//! Everything a run needs goes to the GPU once: the parameters, every
//! training sample's input groups (Grouping in groups.rs, built on the CPU
//! from the pixels) and label, and the rows of all batches in order. Then
//! each batch is two dispatches, recorded ahead of time with no readback in
//! between, so the CPU does not wait for the GPU until the parameters come
//! back at the end.

use super::{fail, Grouping, Model, Real, BATCH_SIZE, STEPS};
use wgpu::util::DeviceExt;

const _: () = assert!(size_of::<Real>() == 4, "the shader computes in f32");

/// Threads per sample. A step's neurons use only as many threads as the
/// layer has neurons (32 hidden), but the eligibility rows after the 32
/// steps (about 15 groups x 32 columns, then 33 x 10) spread over all of them.
const WG: u32 = 128;

/// Batches recorded into one command buffer.
const BATCHES_PER_SUBMIT: usize = 100;

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // f32 and u32 have no padding, so their bytes are the values in memory order.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

/// Train on the batches in order: batch b is the samples rows[b] of x (n x
/// n_in pixels) with these labels; `reverse` picks the reverse-mode
/// eligibility (History::reverse in history.rs). Returns the last batch's mean
/// PC energy.
pub fn train(model: &mut Model, x: &[Real], labels: &[Real], rows: &[&[Real]], reverse: bool) -> Real {
    pollster::block_on(train_async(model, x, labels, rows, reverse))
}

async fn train_async(model: &mut Model, x: &[Real], labels: &[Real], rows: &[&[Real]], reverse: bool) -> Real {
    let (ni, nh, no) = (model.n_in as u32, model.n_hidden as u32, model.n_out as u32);
    // PCSNN_GPU_INFO=1 prints the adapter and when each phase ends.
    let info = std::env::var_os("PCSNN_GPU_INFO").is_some();
    let clock = std::time::Instant::now();
    let phase = |name: &str| if info { eprintln!("{name} done at {:?}", clock.elapsed()) };
    // The compiled pipelines are kept in a file of our own next to the binary
    // (shader-cache/, Vulkan's pipeline cache, which wgpu offers on every
    // Vulkan device), and the NVIDIA driver's own disk cache is turned off.
    // On the Orin the driver's cache writes its index in one of two record
    // layouts, picked per process, and a run finds only entries in its own
    // layout: in the judge's order most runs after the first compiled again
    // (~470 ms), and hits that re-appended an entry took 7-17 ms longer
    // (docs/optimization/orin-notes.md, 12e). Setting __GL_SHADER_DISK_CACHE
    // yourself still overrides this.
    let cache_folder = std::env::current_exe().ok()
        .and_then(|exe| Some(exe.parent()?.join("shader-cache")))
        .filter(|folder| std::fs::create_dir_all(folder).is_ok());
    if cache_folder.is_some() && std::env::var_os("__GL_SHADER_DISK_CACHE").is_none() {
        // Safe: no other thread is running yet to read the environment.
        unsafe { std::env::set_var("__GL_SHADER_DISK_CACHE", "0") };
    }
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        // Only the backend each system uses for compute; starting DX12 next
        // to Vulkan on Windows costs time. WGPU_BACKEND overrides it.
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        // A release build's only default flag validates indirect dispatches,
        // which this program does not use; it costs an internal pipeline at
        // device creation, which took ~17 ms longer in half the runs on the
        // Orin. WGPU_VALIDATION_INDIRECT_CALL=1 turns it back on.
        flags: wgpu::InstanceFlags::empty(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    }.with_env());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await
        .unwrap_or_else(|e| fail(&format!("no GPU adapter: {e}")));
    if info {
        eprintln!("{:?}", adapter.get_info());
    }
    // One subgroup ballot gives the step's hidden spikes as a bit mask when
    // the hidden and the output neurons each fit in one subgroup of 32
    // lanes (NVIDIA's size); otherwise gpu.wgsl tests every hidden neuron.
    let adapter_info = adapter.get_info();
    let ballot = nh <= 32 && no <= 32 && adapter.features().contains(wgpu::Features::SUBGROUP)
        && adapter_info.subgroup_min_size == 32 && adapter_info.subgroup_max_size == 32;
    if info {
        eprintln!("subgroup ballot: {ballot}");
    }
    let pipeline_cache = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
    // Ask for the adapter's limits: WebGPU's defaults are smaller than the
    // workgroup memory the per-sample state may need.
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: (if ballot { wgpu::Features::SUBGROUP } else { wgpu::Features::empty() })
                | (if pipeline_cache { wgpu::Features::PIPELINE_CACHE } else { wgpu::Features::empty() }),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .unwrap_or_else(|e| fail(&format!("no GPU device: {e}")));

    phase("device");
    // The input groups of every training sample, in one u32 buffer:
    // sample_groups, sample_members, the groups' spike trains, the members
    // as input | group << 16, then the members by group.
    let grouping = Grouping::new(x, model.n_in);
    let n = grouping.sample_groups.len() - 1;
    assert!(model.n_in < 1 << 16, "members pack the input into 16 bits");
    assert!(nh <= WG && no <= WG, "gpu.wgsl keeps one neuron per lane");
    let mut packed: Vec<u32> = Vec::new();
    packed.extend(grouping.sample_groups.iter().map(|&g| g as u32));
    packed.extend(grouping.sample_members.iter().map(|&m| m as u32));
    packed.extend_from_slice(&grouping.spikes);
    packed.extend(grouping.members.iter().map(|&(i, g)| i as u32 | (g as u32) << 16));
    let (trains, members) = (2 * (n + 1), 2 * (n + 1) + grouping.spikes.len());
    // The members again, by group: each group's first entry (by the group's
    // index over all samples, plus an end), then the weight rows, inputs in
    // order within a group. So the lane for a group and a column adds just
    // that group's rows, in the same order as before.
    let group_starts = packed.len();
    let group_rows = group_starts + grouping.spikes.len() + 1;
    let mut rows_by_group = Vec::with_capacity(grouping.members.len());
    for k in 0..n {
        let members = &grouping.members[grouping.sample_members[k]..grouping.sample_members[k + 1]];
        for g in 0..grouping.sample_groups[k + 1] - grouping.sample_groups[k] {
            packed.push(rows_by_group.len() as u32);
            rows_by_group.extend(members.iter().filter(|&&(_, mg)| mg == g).map(|&(i, _)| i as u32));
        }
    }
    packed.push(rows_by_group.len() as u32);
    packed.extend_from_slice(&rows_by_group);
    // The most groups of any sample, bias group included (17 here, of NI + 1
    // possible): the workgroup arrays are sized by it.
    let max_groups = grouping.sample_groups.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);
    let alpha = super::alpha();
    let ballot_fn = if ballot {
        "fn ballot(x: bool) -> u32 { return subgroupBallot(x).x; }"
    } else {
        "fn ballot(x: bool) -> u32 { return 0u; }"
    };
    let source = format!(
        "const NI = {ni}u;\nconst NH = {nh}u;\nconst NO = {no}u;\nconst WG = {WG}u;\n\
         const BATCH_SIZE = {BATCH_SIZE}u;\nconst ALPHA = {alpha:?}f;\nconst REVERSE = {reverse};\n\
         const SAMPLE_MEMBERS = {}u;\nconst TRAINS = {trains}u;\nconst MEMBERS = {members}u;\n\
         const GROUP_STARTS = {group_starts}u;\n\
         const GROUP_ROWS = {group_rows}u;\nconst MAX_GROUPS = {max_groups}u;\n\
         const BALLOT = {ballot};\n{ballot_fn}\n{}", n + 1,
        include_str!("gpu.wgsl")
    );
    let descriptor = wgpu::ShaderModuleDescriptor { label: Some("gpu.wgsl"), source: wgpu::ShaderSource::Wgsl(source.into()) };
    // Without wgpu's bounds checks, which add a clamp to every array access
    // and a counter to every loop. Safe because every index in gpu.wgsl stays
    // inside its array for the sizes given above, and every loop ends.
    let module = unsafe { device.create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked()) };

    // Parameters in the shader's layout: each layer's weight rows, then its bias.
    let mut params = Vec::new();
    for (weight, bias) in [(&model.weight_0, &model.bias_0), (&model.weight_1, &model.bias_1)] {
        params.extend_from_slice(weight);
        params.extend_from_slice(bias);
    }
    let labels: Vec<u32> = labels.iter().map(|&l| l as u32).collect();
    let order: Vec<u32> = rows.iter().flat_map(|batch| batch.iter().map(|&r| r as u32)).collect();

    // One 256-byte-aligned uniform slot per batch: first row, size, scale,
    // and whether to compute the energy (only the last batch's is returned).
    let stride = device.limits().min_uniform_buffer_offset_alignment.max(16) as usize;
    let mut uniforms = vec![0u8; rows.len() * stride];
    let mut first = 0u32;
    for (b, batch) in rows.iter().enumerate() {
        assert!(batch.len() <= BATCH_SIZE, "a batch has at most BATCH_SIZE samples");
        let n = batch.len() as u32;
        let slot = &mut uniforms[b * stride..b * stride + 16];
        slot[0..4].copy_from_slice(&first.to_ne_bytes());
        slot[4..8].copy_from_slice(&n.to_ne_bytes());
        slot[8..12].copy_from_slice(&((n as usize * STEPS) as f32).to_ne_bytes());
        slot[12..16].copy_from_slice(&u32::from(b + 1 == rows.len()).to_ne_bytes());
        first += n;
    }

    let storage = wgpu::BufferUsages::STORAGE;
    let init = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
    };
    let params_buffer = init("params", bytes(&params), storage | wgpu::BufferUsages::COPY_SRC);
    let grouping_buffer = init("grouping", bytes(&packed), storage);
    let labels_buffer = init("labels", bytes(&labels), storage);
    let order_buffer = init("order", bytes(&order), storage);
    let batch_buffer = init("batches", &uniforms, wgpu::BufferUsages::UNIFORM);
    let empty = |label, size: usize, usage| {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size as u64, usage, mapped_at_creation: false })
    };
    let n_params = params.len();
    // Per sample: the group rows, layer 1, and each input's group (STRIDE in gpu.wgsl).
    let sample_floats = max_groups * nh as usize + (nh as usize + 1) * no as usize + ni as usize + 1;
    let gradients = empty("gradients", BATCH_SIZE * sample_floats * 4, storage);
    let energies = empty("energies", (BATCH_SIZE + 1) * 4, storage | wgpu::BufferUsages::COPY_SRC);
    let readback = empty("readback", (n_params + 1) * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let storage_entry = |binding, read_only| {
        entry(binding, wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        })
    };
    let data_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("data"),
        entries: &[
            storage_entry(0, false),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            storage_entry(5, false),
        ],
    });
    let batch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("batch"),
        entries: &[entry(0, wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(16),
        })],
    });
    let buffers = [&params_buffer, &grouping_buffer, &labels_buffer, &order_buffer, &gradients, &energies];
    let data = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("data"),
        layout: &data_layout,
        entries: &buffers.iter().enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry { binding: i as u32, resource: buffer.as_entire_binding() })
            .collect::<Vec<_>>(),
    });
    let batch = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("batch"),
        layout: &batch_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &batch_buffer,
                offset: 0,
                size: wgpu::BufferSize::new(16),
            }),
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&data_layout), Some(&batch_layout)],
        immediate_size: 0,
    });
    let cache_file = cache_folder.as_ref().filter(|_| pipeline_cache)
        .and_then(|folder| Some(folder.join(wgpu::util::pipeline_cache_key(&adapter_info)?)));
    let cached = cache_file.as_ref().and_then(|file| std::fs::read(file).ok());
    // Safe: the data, if any, is what get_data gave an earlier run (wgpu
    // checks its header against this adapter and driver).
    let cache = cache_file.as_ref().map(|_| unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: None, data: cached.as_deref(), fallback: true })
    });
    let pipeline = |entry_point| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: cache.as_ref(),
        })
    };
    let (samples, update) = (pipeline("samples"), pipeline("update"));
    // Saved only when it changed (something was compiled), through a
    // temporary file renamed over the old one, so a run never reads a
    // half-written file (wgpu would also reject it as truncated).
    if let (Some(cache), Some(file)) = (&cache, &cache_file) {
        let data = cache.get_data().filter(|data| cached.as_deref() != Some(&data[..]));
        if let Some(data) = &data {
            let temp = file.with_extension(format!("{}.tmp", std::process::id()));
            if std::fs::write(&temp, data).is_ok() {
                let _ = std::fs::rename(&temp, file);
            }
        }
        if info {
            eprintln!("pipeline cache: read {} bytes, wrote {}", cached.as_ref().map_or(0, Vec::len), data.as_ref().map_or(0, Vec::len));
        }
    }

    phase("buffers and pipelines");
    for (start, chunk) in (0..rows.len()).step_by(BATCHES_PER_SUBMIT).map(|s| (s, &rows[s..(s + BATCHES_PER_SUBMIT).min(rows.len())])) {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &data, &[]);
            for (b, batch_rows) in chunk.iter().enumerate() {
                pass.set_bind_group(1, &batch, &[((start + b) * stride) as u32]);
                pass.set_pipeline(&samples);
                pass.dispatch_workgroups(batch_rows.len() as u32, 1, 1);
                pass.set_pipeline(&update);
                pass.dispatch_workgroups((n_params as u32 + 1).div_ceil(64), 1, 1); // + 1: the energy
            }
        }
        queue.submit([encoder.finish()]);
    }

    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&params_buffer, 0, &readback, 0, (n_params * 4) as u64);
    encoder.copy_buffer_to_buffer(&energies, (BATCH_SIZE * 4) as u64, &readback, (n_params * 4) as u64, 4);
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |result| result.expect("reading back the parameters"));
    device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
        .unwrap_or_else(|e| fail(&format!("GPU: {e}")));
    phase("training");
    let view = readback.get_mapped_range(..).expect("mapped");
    let values: Vec<f32> = view.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect();

    let mut rest = &values[..];
    for (weight, bias) in [(&mut model.weight_0, &mut model.bias_0), (&mut model.weight_1, &mut model.bias_1)] {
        let (w, after) = rest.split_at(weight.len());
        let (b, after) = after.split_at(bias.len());
        weight.copy_from_slice(w);
        bias.copy_from_slice(b);
        rest = after;
    }
    // Dropping the last handle to the device makes the driver tear down the
    // GPU context, about 70 ms on the Orin. Keep it instead: run() ends the
    // process with exit_now() after writing, and the kernel reclaims the
    // context. The buffers and pipelines still drop here; they only release
    // their share of the device.
    std::mem::forget((instance, adapter, device, queue));
    rest[0]
}
