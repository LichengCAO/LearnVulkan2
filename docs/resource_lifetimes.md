# Resource ownership and rendering descriptions

Native images belong to `VulkanDetail::ImageResource`, held through
`IntrusivePtr<T>`. Native image views and swapchain generations use
`VulkanDetail::VulkanHandleResource<T>`, whose destructor releases the native
object before releasing parent dependencies. This ownership does not insert
synchronization or wait for GPU work. Native render passes and framebuffers
instead belong solely to the Device's private render-target cache.

## Shared cache synchronization

After Device initialization, serialize each externally synchronized cache
with **all** its users, including hits, publication, rollback, release probes
and teardown. Different keys or output objects can still share one allocator.
Calls with disjoint state can run concurrently, for example sampler and
descriptor layout creation. Keep inputs stable, exclude conflicting accesses
to the same wrapper and account for aliases of native handles. Reading a
finalized description concurrently does not synchronize the caches it selects.

| Entry point | State to coordinate |
| --- | --- |
| `GetOrCreateSampler` | Device sampler map only. |
| `GetOrCreateDescriptorSetLayout` | Device descriptor set layout cache only. |
| `GetOrCreatePipelineLayout` | Pipeline layout cache plus descriptor set layout cache for every child, including empty layouts at sparse indices, even on an outer hit. |
| `_GetOrCreateShaderModule` and `ShaderDetail::CreateStages` | One Device module cache shared by all shader stages and Program types. |
| `CreateComputeShaderProgram`, `CreateGraphicsShaderProgram`, `CreateRayTracingShaderProgram` | Module and both layout caches plus the corresponding pipeline path below. Include temporary Program destruction on failure. |
| `CreateGraphicsPipeline`, `CreateComputePipeline`, `CreateRayTracingPipeline` | Each uses its own Device pipeline cache with null allocation callbacks. All paths coordinate any supplied native `VkPipelineCache` separately. |
| `GraphicsShaderProgram::GetVkPipeline` | Program-local state and, on a local miss, the Device graphics pipeline cache. Every resolved lookup enters the internally locked render-pass cache. Already acquired module and layout handles need no cache lookup. |
| `DestroyPipeline` and Program destructors | With null callbacks and a non-null pipeline, probe graphics, then compute, then ray tracing until a match. Serialize every cache reached. |
| `GetOrCreateRenderPass`, `GetOrCreateFramebuffer` | MyDevice locks both rendering caches with one dedicated mutex, including native creation, publication and teardown. Callers still protect attachment lifetimes. |

The Device allocators above have no internal locking of their own. Destroying
or clearing Sampler, layout or ShaderModule wrappers accesses no cache.
Program destruction probes once per non-null stored pipeline. Each probe reads
the caches without evicting entries. A miss in every cache destroys the native
pipeline. Non-null allocation callbacks bypass all three caches for creation
and destruction. Match callbacks and never destroy a borrowed pipeline directly.

For example, a failed ray tracing group handle query destroys a temporary
Program **inside creation**. Its cleanup can read both graphics and compute
caches before finding the ray tracing pipeline. Cover these accesses even when
the output stays empty. The Program does not retain or access the caller's
`VkPipelineCache` during destruction.

Both `CreatePipelineCache` overloads create independent caller-owned native
objects. `GetPipelineCacheData` and `DestroyPipelineCache` access that handle
directly. Coordinate both data reads (size and bytes), output storage and
destruction with all uses of the same native cache across pipeline families
and Programs. The RHI adds no lock. `IsPipelineCacheValid` reads a supplied
header and stable physical device properties only. `GetRayTracingShaderGroupHandles`
uses the live pipeline directly without reading the Device caches.

`DeviceContext::CommitCommandsToQueue` and `ExecuteCommandsAndWait` reach
graphics lazy lookup and the slot's [dynamic descriptor pool](descriptor_pool.md#internal-dynamic-pools)
during serial preparation. Coordinate graphics accesses across contexts and
direct callers. Built-in recording workers use prepared handles. Compute and
ray tracing getters read stored handles. Keep Programs and resources alive for
their uses and synchronize any application callbacks separately.

### Device creation and borrowed Vulkan handles

`MyDevice` remains the public entry point. Its private `CoreOwner` value
keeps the Vulkan instance, surface, selected physical device, logical device,
properties, negotiated features, queues and family indices
together. The handle getters read the vk-bootstrap objects directly.
The window owns GLFW callbacks and the swapchain owns its current generation.
Replacing a swapchain leaves the core handles unchanged.

**Source compatibility.** Replace direct field reads as follows and rebuild
consumers. Assigning handles or changing family indices through the facade
is no longer supported. The existing `GetVkDevice()` is now `const noexcept`.
Update any explicitly typed pointer to that member or use
`auto getter = &MyDevice::GetVkDevice;`.

| Former expression | Replacement | Result |
| --- | --- | --- |
| `device.vkInstance` | `device.GetVkInstance()` | `VkInstance` |
| `device.vkSurface` | `device.GetVkSurface()` | `VkSurfaceKHR` |
| `device.vkPhysicalDevice` | `device.GetVkPhysicalDevice()` | `VkPhysicalDevice` |
| `device.vkDevice` | `device.GetVkDevice()` | `VkDevice` |
| `device.queueFamilyIndices` | `device.GetQueueFamilyIndices()` | `const MyDevice::QueueFamilyIndices&` |

On the main thread, `Create()` initializes Volk and the window, creates
the core, sets up allocators and caches, then creates the swapchain.
Repeated creation of a live Device does nothing. Setup and rollback are
synchronous. Before creation, after failed creation and after `Destroy()`,
the four getters return null handles and the family indices are empty.
Failure permits retry. If no dedicated transfer family is available,
the graphics and compute family can also handle transfers.

Use handles only during the successful Device lifetime that supplied them.
Copies neither retain the Device nor change when it is destroyed. A saved
value can still be non-null after teardown. The family reference views the
Device's current state. Copy the indices for a snapshot and reacquire them
for a new Device lifetime. Getters perform no synchronization. Keep the
Device stable during reads and follow the existing
[queue synchronization rules](#queue-synchronization-and-default-inline-execution)
when calling Vulkan directly.

### Device teardown

First `GetInstance()` initializes the singleton without locking. Serialize
that first access, Device creation, destruction and recreation against related
operations. Complete GPU use and release contexts, pools, Programs, externally
owned native objects and retained resource versions while their dependencies
are live. A queue lock, cache lock or atomic reference count cannot guarantee
this lifetime.

`MyDevice::Destroy()` also runs from the initialized Device's destructor. It
releases the inline executor, descriptor set layout cache, swapchain wrappers
and Device generation reference, ray tracing, compute and graphics pipelines,
modules, pipeline layouts, rendering cache, samplers and VMA before destroying
the native Device. It then destroys the surface and instance before releasing
the window and terminating GLFW. It does not wait for the GPU or drain other
owners' pools.
The rendering cache still takes its mutex. Other cache teardown relies on
caller exclusion. Old borrowed handles become unusable even if a recreated
Device returns the same values.

## Buffer ownership

`Buffer` retains synchronous public `Create(const BufferCreateInfo&)` and its
`RefCounted` base. It has no public `Destroy()` or release alias. Its `noexcept`
destructor releases owned resources; use scope or an external owner's `reset()`
for early release. Other strong references keep the Buffer alive. `IsValid()`
reports whether this Buffer owns a native buffer. Copying and assignment are
disabled; the `noexcept` move constructor transfers storage, information and
the view cache, leaving the source empty without transferring reference counts.
Move only when callers can preserve the existing facade-address and reference
lifetime requirements.

```cpp
BufferCreateInfo info{};
info.SetBufferSize(4096);
info.SetBufferUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
auto buffer = MakeIntrusive<Buffer>();
buffer->Create(info);
// Record, submit, and complete all native uses before the final release.
buffer.reset();
```

CreateInfo does not require Finalize. Size and usage default to zero so omitted
required values are rejected. Creation checks an empty target, valid inputs and
available Device/allocator before native work. It creates and binds in temporary
storage and publishes only on success. Duplicate creation preserves the old
buffer and views; a failed creation leaves an empty target and permits retry.

Private `BufferStorage` owns the creating VkDevice, VkBuffer and a move-only
`MemoryAllocation`. Public headers do not expose VMA types. MemoryAllocation owns
one VmaAllocation and borrows its originating VmaAllocator; it maps directly from
that allocation and caches a single mapped address. Repeated Host transfers reuse
the mapping. A mapping failure leaves no cached address and permits retry.
Neither mapping nor release looks up VkBuffer in an allocation table.

`Buffer::UploadToDeviceInline(buffer, offset, source, size)` and
`Buffer::DownloadFromDeviceInline(buffer, offset, destination, size)` copy byte
ranges synchronously. Buffers requested with both `HOST_VISIBLE` and
`HOST_COHERENT` map directly. Other Buffers use a temporary coherent staging
allocation and require `TRANSFER_DST` for uploads or `TRANSFER_SRC` for
downloads. Valid empty transfers complete without mapping or submitting.

Default staging transfers use the Device's compute queue and may run from any
Host thread after device initialization. Overloads taking `DeviceContext&` and
`QueueFamilyType` use the selected queue when staging and follow the context's
thread affinity. Callers complete conflicting uses and arrange producer memory
dependencies and queue-family ownership before transferring. For a mapped
download after GPU writes, this includes making those writes visible to Host
reads. Staged downloads copy into the Host destination after successful GPU
completion.

`View()` retains its borrowed-pointer interface and per-Buffer cache. Views do
not independently retain the parent Buffer; callers keep it alive and coordinate
cache access. Creation and cache publication failures release unpublished views.
Cleanup destroys BufferViews, unmaps owned mappings, destroys VkBuffer, and then
frees its allocation. Saved creation dependencies are used for release, without
a MyDevice singleton lookup or implicit GPU wait.

After Device initialization, independent Buffers may create, map, write, create
views and release on different threads. One Buffer, its allocation, and its view
cache require exclusion of conflicting accesses. Different resources share VMA's
internally synchronized allocator; the RHI adds no allocator lock. Resource
creation, movement and reference counting do not synchronize GPU memory access.

Keep Device and VmaAllocator alive until all Buffers are released, and complete
GPU use before final release. Device/allocator initialization, destruction and
recreation require exclusive access. Buffer command and descriptor retention
behavior is unchanged. Buffer and Image allocations now travel with their
resource owners; MemoryAllocator keeps no native-handle allocation tables.

## Image values and resource versions

`Image` is a noncopyable, nonmovable RefCounted facade with synchronous public
`Create()` and a `noexcept` destructor. It has no public `Destroy()` or release
alias; use scope or release an external owner to end its lifetime. Create only
accepts an empty target and publishes after native creation, allocation, binding
and resource construction all succeed. Repeated Create fails before native work
and preserves the existing image, information and cached views. Failed creation
leaves an empty target and permits retry.

Reconstruction uses a new Image owner. `ImageView` is a copyable value retaining
its original native view, image and allocation, even after the original Image
facade is destroyed. Its `Reset()` drops that value's reference; other copies
remain valid. References point to resource objects, never back to facades or
their caches.

```cpp
ImageCreateInfo info;
info.SetUsage(VK_IMAGE_USAGE_SAMPLED_BIT);
info.CustomizeSize2D(512, 512);
ImageView retained;
{
    auto image = MakeIntrusive<Image>();
    image->Create(info);
    retained = image->View();
} // retained still owns the native view, image and allocation
// Complete all native uses before releasing the last retained reference.
retained.Reset();
```

ImageCreateInfo needs no Finalize. Explicit dimensions do not read swapchain
state; default two-dimensional dimensions use the current nonzero swapchain
extent, which the caller keeps stable during creation. Invalid required fields
and basic dimension/type/mip/sample combinations fail before native creation.

Private ImageResource owns an ImageStorage containing the saved creating
VkDevice, native handle, native-ownership flag, MemoryAllocation and optional
swapchain-generation reference. Public Image headers expose no VMA types. VMA
allocation is returned directly from AllocateForVkImage; no handle-to-allocation
lookup or separate FreeMemory(VkImage) path exists. An owned native image is
destroyed before its allocation is freed, using saved dependencies without a
MyDevice singleton lookup. Views retain their ImageResource, ensuring native
view destruction precedes native image destruction. Native creation, resource
construction and cache-publication failures release unpublished resources.

ImageView information is a snapshot: creating a replacement Image owner cannot
change an old view's handle, dimensions, format or subresource range.
`ImageView::Information::width/height/depth` are mip zero dimensions of the source
image. `GetViewSize()` returns dimensions at the selected base mip. Remaining
mip/layer counts are resolved when the view is created.

`ImageView::GetResourceId()` returns a nonzero identity for each native view
instance, or zero for an empty value. Copies of a view have the same ID. A new
native instance receives a new ID even if Vulkan recycles an old handle value.
IDs are non-owning and provide no validity tracking.

`Image::View()` caches views with strong references. `ClearViewCache()` drops
only those references and does not invalidate external views or wait for GPU
work. Image destruction drops its cache and current resource references; external
references can keep both native objects and allocation alive. View creation uses
the parent resource's saved VkDevice and publishes complete metadata and resource
ownership together; a failed request preserves prior cached entries.

After Device initialization, independent ordinary Images may create, cache views
and release concurrently. Callers exclude conflicting access to one Image/view
cache and one ImageView wrapper. Independent copied view values can be released
on separate threads; VMA handles allocation synchronization and no RHI allocator
locks are added. Swapchain recreation, acquire/present and final generation
release still require coordination of their related shared state. Keep Device
and allocator alive through every resource reference, exclude teardown/recreation
from related operations, and complete GPU uses before the final native release.
No Image/view release waits for GPU completion implicitly.

### Window and input

The singleton `MyDevice` owns one private `WindowOwner` value. It controls
process-wide GLFW initialization and termination for the single window.
Use the main thread for the window lifecycle, event processing, input and
swapchain recreation. Do not initialize or terminate GLFW independently.
Calling `Create()` again on a live Device keeps the same window. A failed
GLFW initialization leaves nothing to release. If window creation fails
after initialization, the owner terminates GLFW immediately. Later Device
setup failures use the normal teardown order, releasing the Vulkan surface
and instance before destroying the window and terminating GLFW. Repeated
`Destroy()` calls are safe.

Use `MyDevice::GetWindow()` in place of the former `pWindow` field. The
pointer is null without a window and borrowed until teardown. Shut down
clients such as ImGui first. Preserve GLFW's window user pointer, which
identifies the stable `WindowOwner`, and chain the installed callbacks.
`StartFrame()` polls events. The cursor callback saves the last coordinates.
`GetUserInput()` copies those coordinates and samples keys and mouse buttons
synchronously on each call. Recreating the window resets the coordinates.

The framebuffer callback only sets a CPU resize flag. `NeedRecreateSwapchain()`
combines it with the swapchain's own recreation request. A successful
replacement clears both signals. Callers still initiate recreation explicitly.

### Swapchain generations

`MyDevice` owns the Vulkan instance, surface, device and queues. Its private
`SwapchainOwner` holds the current generation, imported image wrappers, extent,
format and recreation requests from Vulkan. The generation alone owns the
native `VkSwapchainKHR`. It destroys the handle on its creating device at final
release. The public `vkSwapchain` field has been removed. Use the existing
acquire, present, extent and format methods on `MyDevice`.

An acquired `SwapchainImage*` is borrowed. Finish the frame before recreation.
Each wrapper owns its render-finished semaphore and borrows the acquire
semaphore. Private import requires an empty target. The imported image retains
the generation, has no VMA allocation and never calls `vkDestroyImage`.
A copied `ImageView` or retained image resource
can keep an old generation alive after the wrappers are gone. Only images
from the current generation can be acquired or presented.

`RecreateSwapchain()` waits for a nonzero framebuffer size and performs the
existing device idle wait. If surface queries fail, the chosen extent is zero
or opaque alpha is unsupported, the current generation stays in place with
recreation still requested. The owner keeps the previous generation alive
through native creation and passes its handle as `oldSwapchain`. Vulkan can
retire that handle even if creation fails. Once passed to Vulkan it cannot
be reused for acquisition or another replacement. A new generation becomes
current only after image enumeration, imports and semaphore creation succeed.
Failure after native creation releases the incomplete wrappers and the new
generation synchronously. Retry recreation before acquiring again.

Serialize resize callbacks, swapchain operations and final generation release.
Presentation takes the same native queue lock as submissions on aliased roles.
Release retained resources and finish GPU uses before Device teardown. Teardown
clears the wrappers and their semaphores before dropping the current generation
reference, all while the device and surface are live. It adds no GPU wait.

## BLAS ownership

`BottomLevelAccelStruct` retains synchronous public
`Create(const BottomLevelAccelStructCreateInfo&)` and its `RefCounted` base.
It is noncopyable and nonmovable, has a `noexcept` destructor, and exposes no
public `Destroy()` or release alias. `IsValid()` reports whether it owns a
KHR acceleration structure or fixed NV Cluster BLAS storage. Use scope or release an external owner's reference for early cleanup;
other strong references keep the complete BLAS alive.

Creation accepts only an empty target. Repeated Create fails before native
queries or resource creation and preserves the existing handle, device address,
flags, build sizes, scratch alignment and geometry layout. Rebuild with a new
BLAS owner. CreateInfo keeps its current defaults and requires no Finalize.
Creation checks Device, PhysicalDevice, allocator and required native entrypoints
before queries, retains the existing geometry/device-limit validation, and
publishes only after backing Buffer, native AS and nonzero address all succeed.
Failures release temporary resources, leave an empty target and permit retry.

`SetClusters(count)` replaces triangle/AABB descriptions. In this mode Create
queries NV Cluster BLAS sizes for one explicit destination and owns an aligned
storage Buffer with the default build flags. `GetDeviceAddress()` returns that
destination and `GetVkAccelerationStructure()` returns a null KHR handle.
Use the NV indirect command to build it. Setting triangles or AABBs, or
assigning `info = {};`, clears its cluster capacity.

Private `VulkanDetail::AccelerationStructureStorage` saves the creating VkDevice
and owns the native AS and backing Buffer. The public header exposes no VMA
types. Final release destroys the AS before releasing the Buffer, which then
releases its allocation; cleanup uses saved creation dependencies without a
MyDevice lookup. Creation does not execute a GPU Build, and destruction does not
implicitly wait for GPU work.

After Device initialization, independent BLAS instances may create and release
concurrently, including final strong-reference releases on different threads.
Callers exclude conflicting access to one BLAS and keep inputs stable during
creation. VMA internal synchronization remains enabled; Device, allocator and
native dispatch must remain valid through final release, and teardown/recreation
must not overlap related operations. Finish all GPU uses before final release.

CreateInfo copies ordered geometry Limits containing capacities, formats and
flags, without Buffer bindings or strides. `BuildAccelStructCommandInput` combines
target selection with actual triangle/AABB input descriptions. Selection validates
the corresponding nonempty prefix of Limits and snapshots Host metadata; failed
selection preserves state. Successful reselection clears UPDATE and keeps scratch;
Assigning `input = {};` clears both. These AS descriptions expose no Reset;
copies/moves retain no resources.

The span-based Build command validates the complete batch before appending one
native KHR command. It snapshots all arrays and prepares native pointers before
recording, which performs no queries, uploads or allocations. Tasks must be
independent, with distinct destinations, no cross-task source/destination conflicts
and disjoint scratch/storage write regions. In-place UPDATE is allowed. Callers
preserve previous actual build counts, topology, transform presence and the other
Vulkan UPDATE constraints; GPU history and dependencies hidden in GPU data cannot
be inferred from creation Limits. Typed Copy remains borrowed as well.

Vertex/index/transform buffers, scratch buffers and TLAS references to BLAS remain
borrowed; callers preserve resource lifetimes through recording and GPU completion.
`GetMemoryRequirements()` exposes saved storage/scratch requirements without querying
the Device. KHR UPDATE scratch is present only for ordinary AS created with
`ALLOW_UPDATE`; a present zero is distinct from an absent UPDATE requirement.
Input array capacity and GPU record layouts are described separately.

## TLAS ownership

`TopLevelAccelStruct` follows the BLAS empty-target `Create()` and RAII contract:
it is RefCounted, noncopyable/nonmovable, exposes `IsValid()` and has a `noexcept`
destructor with no public `Destroy()` or release alias. Duplicate creation fails
before native queries and preserves the existing handle, flags, build sizes,
scratch alignment and layout. Rebuild with a new owner. Failures leave an empty
object and allow retry.

Both AS types own the same private `AccelerationStructureStorage`, which saves
VkDevice and destroys native AS before its backing Buffer and allocation. TLAS
creation validates initialized dependencies and its required native entrypoints,
then prepares metadata and resources locally before publication. It does not
query a BLAS address, upload instances or perform a GPU Build. CreateInfo requires
an explicit positive `SetMaxInstanceCount`; default construction or assignment from `{}` is unconfigured. The
actual BUILD count may be zero, with a zero instance address.

`TopLevelAccelStructBuildInfo::CommitToDeviceInline` is a separate static upload
operation and never requires a TLAS owner. Its Host descriptions hold raw BLAS
addresses; zero encodes an inactive instance. The entire list is validated and
encoded before one synchronous Buffer upload. An empty list accepts an uncreated
destination Buffer without Device access. Noncoherent/device-local destinations
use Buffer's staged-transfer contract and require transfer-destination usage.
`SetInstancesTarget` borrows already encoded packed instances by address and count;
it never uploads. TLAS retains no referenced BLAS, instance or scratch resources.
Callers preserve their native lifetimes for all uses, including BLAS references
used by a built TLAS.

Independent TLAS instances can create and release concurrently, including final
strong-reference release from any thread. Same-instance conflicts require caller
exclusion. Keep Device/allocator/native dispatch stable and alive through final
release, exclude teardown/recreation, and complete GPU work before release. No
automatic retention, internal lock or GPU wait is introduced.

`TopLevelAccelStructBuildInfo::GetBuildInfoLayout()` is a static Host-only query for the
64-byte packed GPU instance layout and its 16-byte input address alignment. It
requires no owner or Device. [GPU input layout](acceleration_structure_gpu_layout.md)
describes the transform rows, packed words and borrowed BLAS address.

## Partitioned TLAS ownership

`PartitionedTopLevelAccelStruct` owns one device-local Buffer and its allocation,
with a 256-byte aligned address and no KHR AS handle. Synchronous public `Create`
queries sizes and allocates empty storage; it never uploads, builds, submits or
waits. Creation requires positive slot, ordinary-partition and per-partition
capacities; global capacity defaults to zero. Partition translation and build
flags are saved for identical size-query/build inputs. Native pNext nodes are
rebuilt locally and never retained. Failure leaves an empty, retryable owner;
duplicate creation preserves the existing owner. Getters read only saved Host
metadata; valid storage does not mean GPU-ready contents.

The owner is RefCounted, noncopyable/nonmovable, has a noexcept destructor and no
public Destroy/Reset. Buffer RAII releases native storage/allocation synchronously
using saved creation dependencies, without GPU waits or a MyDevice lookup. Finish
all GPU uses before final release. Independent owners may create/release
concurrently; callers exclude conflicts on one owner and keep Device, allocator
and dispatch alive/stable through final release. Device teardown/recreation is
exclusive relative to these operations. PTLAS feature negotiation is independent
of CLAS; unsupported hardware rejects PTLAS creation without preventing ordinary
Device initialization.

CommandInput transactionally snapshots target capacities, options, sizes and
borrowed addresses together with the outer operation/count input. Reselection
clears source and preserves scratch; failed setters preserve the old snapshot.
Source selection follows target selection and requires exact creation compatibility.
Copies/moves hold no strong resource references; assignment from `{}` clears the
input. A command owns the appended Host snapshot and no longer accesses Input or
owner. Recording only constructs stack-local native parameters and issues one
native build. It performs no size query, upload, allocation, submit or wait.

All PTLAS builds, including source builds, use buildScratchBufferSize; KHR UPDATE
scratch is absent. Outer input storage uses the independent
`AccelStructGpuLayout::Partitioned::OperationBufferSize` budget of 72 accessible bytes,
with an independent required GPU uint32_t count bounded by three. Host append
checks range alignment, overflow and known overlaps; an identical source and
destination address allows in-place modification. A distinct source remains
unchanged and its persistent contents carry forward. Builds require a
compute-capable queue outside rendering scopes, without CLAS pipeline opt-in.

The four static CommitToDeviceInline helpers are optional CPU encoders/uploads,
independent of any owner. Empty spans are no-ops; invalid encodings cannot modify
the destination. Coherent Host memory uses mapped copy; other memory follows the
Buffer staged-transfer contract and requires transfer-destination usage. These
uploads execute no PTLAS build. Shaders can instead produce every record/count
using the [GPU ABI](acceleration_structure_gpu_layout.md#partitioned-tlas).

Callers preserve owners, input/count/scratch Buffers and all referenced BLAS
through GPU use; commands retain none of them. The producer enforces actual
indices, partition occupancy, translation enablement, unique operations/indices
and UPDATE_INSTANCE history. Callers synchronize task/count producers, source
reads, AS/scratch writes, consecutive builds and later traversal, including queue
ownership transfers. Host code neither reads GPU arrays nor infers history or
hidden reference dependencies. No CPU instance mirror, dirty list or ready flag
is maintained. The optional smoke checks construction and completion without
claiming traversal coverage.

## Cluster acceleration structure batches

The caller owns the buffers for tasks, GPU count, scratch, output storage and
tables. Every cluster command borrows their device addresses. An implicit build
places objects in caller-allocated contiguous storage and writes their addresses.
An explicit build reads caller-populated addresses and writes to those destinations.
For a table slice, pass the Buffer's device address plus the byte offset and keep
enough aligned space after the offset for the command's maximum count.

An explicit destination may be an aligned suballocation or a fixed object owned
by `ClusterLevelAccelStruct` or a cluster-mode `BottomLevelAccelStruct`. A fixed
owner allocates one Buffer. Its `IsValid()`, `GetDeviceAddress()` and
`GetMemoryRequirements()` report saved Host allocation state. A failed Create
leaves an empty, retryable owner. A duplicate Create preserves the existing
address and requirements. The caller fills table entry `i` with the address of
destination `i` and ensures task `i` fits that destination's capacity and formats.
Retain each destination separately through its final dependent GPU use.

The four static `CommitToDeviceInline(infos, buffer, offset)` encoders for direct,
template, instantiate and Cluster BLAS tasks validate task representation, addresses,
strides and the upload range before one upload. Direct encoding uses each task's
vertex format and index type; instantiation uses each task's vertex format to
resolve a zero vertex stride and queries the active physical device for template
address alignment. Callers guarantee format support, matching templates/build
formats and compliance with the eventual build's task, per-task and aggregate
budgets. Cluster BLAS uploads require a host-visible, host-coherent Buffer;
direct, template and instantiate uploads also support Buffer's staged transfer path.
All four BuildInfo types expose static `GetBuildInfoLayout()` queries for their
GPU record stride and input address alignment; they access no owner or Device.
Field offsets and bit encodings are documented in [GPU input layout](acceleration_structure_gpu_layout.md).
Raw template addresses carry no Host topology metadata.
The caller guarantees their base ID is zero, their formats match and their actual
counts fit the batch's per-task and aggregate budgets.

For templates, query `GetClusterTemplateMemoryRequirements(limits, maxCount)`
on the implicit input, then allocate aligned template storage, scratch and an
output table of `maxCount` device addresses.
`SetClusterTemplateTarget(limits, maxCount, storageAddress, outputReferencesAddress)`
binds the template storage and output table to that operation.
Task records and an optional GPU count may be shader-produced; the CPU template
upload helper is optional. The producer bounds counts and consumers use only the
active prefix. Callers synchronize task/count writes, template/table writes and
dependent shader/AS reads, and explicitly submit and wait when needed. CPU address
readback copies the active prefix into caller-owned Host memory.
Keep index inputs through template building, vertices through instantiation, and
template storage through the last dependent instantiation or template operation.
When producer and consumer use different queue families, account for the
sharing mode and ownership of each caller-provided Buffer.

`ClusterBottomLevelAccelStructBuildInfo::SetClusterReferences(address, count)` borrows a
packed array of `VkDeviceAddress` values. It requires a nonzero, aligned address,
a positive count and a non-overflowing address range, and stores only the address
and count. It retains no source owner and does not inspect the table contents or
allocation capacity. Callers ensure the addressed range contains valid built
CLAS references, synchronize GPU-produced table contents and retain the table
through the BLAS build. Retain the underlying CLAS storage through the last GPU
use of every Cluster BLAS referencing it, including traversal via a TLAS.

Cluster allocation queries are static and independent of CommandInput bindings.
Implicit and explicit inputs expose `GetClusterMemoryRequirements(limits, maxCount)`,
`GetInstantiateClusterMemoryRequirements(limits, maxCount)` and
`GetBottomLevelAccelStructMemoryRequirements(limits, maxCount)`; the implicit input
also exposes `GetClusterTemplateMemoryRequirements(limits, maxCount)`. They query
the Device synchronously. Compute Sizes instead exposes operation-specific static
`GetXxxBuildScratchRequirements(limits, maxCount)` queries that return size and alignment
together. MOVE returns the same pair in each mode. For template-index queries, use
`GetScratchAlignment()` alongside the native build sizes.
Each task record's `GetBuildInfoLayout()` returns both `addressAlignment` and
`GetBufferSize(maxCount)` for full-capacity task bytes across command modes.
Task-byte calculations require a positive count and use only Host ABI data.
Owners continue to expose saved requirements through `GetMemoryRequirements()`;
KHR UPDATE scratch is absent for Cluster operations.

Each CLAS CommandInput snapshots operation, limits, maximum count and borrowed
addresses. Raw implicit setters take `(limits, maxCount, storage, outputReferences)`,
raw explicit setters take `(limits, maxCount, destinationReferences)`, and Compute
Sizes setters take `(limits, maxCount, outputSizes)`. A failed selection preserves
the previous target. Successful reselection replaces target bindings and clears
the optional size table while preserving arguments, scratch and GPU count.
Copies and moves contain independent Host snapshots without resource ownership;
the moved-from target becomes invalid. CommandInputs store no memory requirements
or per-destination allocation ranges. `SetScratchAddress` preserves the literal
address, so the caller supplies zero for a zero scratch requirement.

Target selection, command append and recording query no native sizes/properties
or Buffer device addresses. Callers guarantee AS/scratch capacities, device-specific
alignment and nonconflicting allocation ranges. Host checks retain description completeness,
positive capacities, required addresses, fixed ABI alignment, overflow and known
task/count/output-array overlaps, as well as feature/entrypoint, compute-queue and
outside-rendering requirements. Commands borrow GPU arguments, scratch, count,
address tables, size tables and destination storage. Compute Sizes writes packed
`uint32_t` values. Implicit operations can write the same output alongside packed
addresses, and explicit operations can read an optional size table. Host overlap
checks treat explicit address and size tables as inputs.
Each appended command freezes its Host snapshot. With no count address it uses the
full capacity and requires valid tasks for that whole range. Otherwise the GPU
count supplies the actual number and its producer must ensure it does not exceed
capacity. The RHI neither reads back nor clamps that value. A zero read from a
supplied count Buffer builds no structures but still executes a native command
with the existing queue requirements. Only the active prefix of output references
and sizes is valid. Inactive entries retain their previous contents. Uploading a
shorter BuildInfo span leaves the command count unchanged. Include the relevant
transfer usage on tables that the caller initializes or reads back by transfer.

Independent Buffer allocations and releases follow the Buffer/VMA synchronization
contract. Keep Device and allocator alive through final release, and complete
conflicting GPU accesses before reusing any storage. Programs using these
structures retain the existing externally synchronized pipeline/module/layout
cache and final-release contracts.

MOVE and template-index queries use raw caller-managed addresses. MOVE snapshots
the object type, total byte budget and overlap setting. The caller selects built
sources of that type, supplies sufficient destination capacity at the type's
alignment and ensures the native overlap requirements. Keep source and destination
storage alive through execution. Moving a Cluster BLAS preserves its dependency
on the referenced CLAS, so retain those resources through dependent GPU use.
Order previous accesses and dependent reads of the destination through explicit
synchronization.

For a destructive MOVE of triangle CLAS, finish GPU uses of every enclosing
Cluster BLAS before the move. Synchronize the MOVE writes with a BLAS rebuild
using the new CLAS addresses, then synchronize the rebuilt BLAS with traversal.
A no-overlap copy preserves the source cluster. An existing BLAS continues to
use that source and requires its storage through the last dependent GPU use.
To use the copy, build a BLAS with the copied cluster's address.
[Vulkan MOVE operation](https://docs.vulkan.org/refpages/latest/refpages/source/VkClusterAccelerationStructureOpTypeNV.html)

Template-index queries snapshot triangle limits and require revision 3 or newer
of the enabled extension at dispatch. Retain built source templates through the
query and output buffers through their consumers. The operation emits an opaque
GPU payload, with native size-query values exposed by the matching CommandInput.
Sizing, binding, appending and recording follow the same ownership and
synchronization contracts as the other cluster commands.

## SBT ownership

`ShaderBindingTable` retains synchronous `Create()`, record setters, `Commit()`
and region queries. It is noncopyable/nonmovable and is not RefCounted. Its
`noexcept` destructor releases the owned Buffer and Host data; there is no public
`Destroy()` or release alias. Default destruction does not access MyDevice.
Use scope or an external owner's `reset()` for early release; `IsValid()` reports
whether it owns a created backing Buffer.

Creation requires an empty target and initialized Device/allocator dependencies.
It reads cached ray tracing properties and prepares group metadata, layouts,
zeroed Host records and backing Buffer in temporary state before publishing.
Failure leaves an empty, retryable target; duplicate creation preserves existing
records, layout and uploaded data. Changing capacities requires a new SBT owner.
Create does not implicitly Commit records.

Group handles and record data are owned CPU copies, independent of the source
CreateInfo or Program's lifetime. GPU execution still requires a live compatible
pipeline. Record setters validate before writing; Commit uploads through Buffer
and can be retried after a mapping failure. Capacity, payload, alignment and region
semantics are described in [shader binding tables](shader_reflection_binding.md).

Independent SBT instances may create, edit, upload, query and release on different
threads under stable Device/allocator/cached-property dependencies. Callers
exclude conflicting access to one SBT and complete all GPU uses before releasing
it or updating records still in use. TraceRays snapshots region values without
retaining the SBT or backing Buffer. Buffer's saved dependencies and VMA
synchronization handle release; there is no implicit GPU wait or deferred cleanup.

## Rendering descriptions and native cache

`RenderPassDesc` is noncopyable and nonmovable. Its `Finalize()` resolves names,
validates attachment/subpass settings and publishes an immutable CPU snapshot;
`Finalize()` and `IsFinalized()` need no Device or Vulkan calls.
`GetSubpassCount()`, `GetClearValues()` and `GetAttachmentIndex(name)` require a
finalized description. Successful edits invalidate its current snapshot while
existing command and Graphics state snapshots remain unchanged.

`FramebufferDesc` is copyable and movable. `SetImageView(name, view)` stores only
the resource ID, raw VkImageView and attachment metadata; it retains no Image or
ImageView references. `Reset()` clears this CPU description. Dimensions default
to the minimum available size and layer count across the supplied views.
`CustomizeSize(width, height, layers)` supplies explicit dimensions, which are
required for an attachment-free framebuffer. Every attachment must select one
mip and satisfy the pass's format, sample count and usage requirements.

Native lookup uses these Device entries:

```cpp
auto nativePass = device.GetOrCreateRenderPass(passDesc);
auto nativeFramebuffer = device.GetOrCreateFramebuffer(passDesc, framebufferDesc);
```

The return values are borrowed VkRenderPass and VkFramebuffer handles. There are
no public RenderPass or Framebuffer facade types, per-object release operations
or public rendering allocator getter. The Device owns every cached native
object until teardown and destroys framebuffers before render passes. Native
creation and cache publication complete synchronously; failed publication rolls
back the new native object.

Render-pass keys contain the full native description. Attachment names and clear
values remain Host metadata and do not affect native reuse. Framebuffer keys
contain the native render pass, ordered attachment IDs and handles, dimensions
and layer count. These caches have no eviction: changing attachments can
accumulate native framebuffers until Device teardown. Cached framebuffers retain
no attachment resources. After an attachment's native view is destroyed, its old
FramebufferDesc and queued snapshots must never be used again, even if a native
handle with the same numeric value later exists.

A dedicated MyDevice mutex guards both caches' lookup, native creation,
publication and teardown. The private RenderTargetCache allocator has no locks
of its own. This mutex covers only rendering cache state; Program-local state,
pipeline/layout caches and their release paths keep their existing caller
synchronization requirements. Concurrent readers may use one finalized
RenderPassDesc; callers exclude conflicting description mutation and access to
one CommandBuffer. Device initialization, destruction and recreation still
require exclusive access relative to related resource operations.

## Recording and GPU completion

`BeginRenderPass(passDesc, framebufferDesc, x, y, width, height[, clearValues], contents)`
copies an immutable pass snapshot and borrowed attachment metadata during Host
enqueue. It calls no Vulkan functions and creates no native rendering objects.
The overload without clear values copies the pass's defaults; the explicit
overload copies the supplied values. Both descriptions may be edited or
destroyed after enqueue because the command owns its CPU snapshot.

FrameSlot serial preparation obtains native rendering handles before worker
recording, including command buffers with no Program bindings. `Record()` uses
the prepared handles and performs no cache lookup or native creation. Graphics
state selects a finalized description with `SetRenderPassSubpass(desc, index)`;
binding without an explicit target uses the active rendering description and
subpass. `GraphicsShaderProgram::GetDefaultRenderPassDesc()` exposes its default
description as a const reference.

Rendering descriptions and commands do not automatically retain attachments.
The caller keeps each native image/view alive through preparation, recording
and GPU execution, or requests command retention explicitly:

```cpp
const RenderPassDesc& pass = program.GetDefaultRenderPassDesc();
ImageViewInfo attachmentViewInfo;
attachmentViewInfo.CustomizeMipLevels(0, 1);
auto color = colorImage.View(attachmentViewInfo);
auto depth = depthImage.View(attachmentViewInfo);
FramebufferDesc framebuffer;
framebuffer.SetImageView("outColor", color);
framebuffer.SetImageView("__depth", depth);

CommandBuffer commands;
commands.KeepAlive(color);
commands.KeepAlive(depth);
commands.BeginRenderPass(pass, framebuffer, 0, 0, width, height);
commands.BindGraphicsProgram(program);
commands.SetViewport(0.f, 0.f, float(width), float(height));
commands.SetScissor(0, 0, width, height);
commands.Draw(3);
commands.EndRenderPass();
```

`KeepAlive(Image)` and `KeepAlive(ImageView)` preserve their native resource
version. Other typed image commands retain their existing automatic image
references. ShaderResources and DescriptorSetDesc continue to copy image views
rather than retaining pointers to local view values.

Command references move into the recording result before CPU command storage
is cleared. After a successful submission, the frame slot retains the
references until its queues complete and its callbacks run. A failed
recording is discarded. Other recordings remain queued in order for retry
if recording or submission fails. RenderGraph discards its own unsubmitted
batch on failure because its synchronization edges expire with execution.
`ExecuteCommandsAndWait()` uses its own HostFence completion callback. If the
native wait fails, it resolves pending work before releasing its temporary
command pool and propagating the error.

Native callbacks can use the same explicit image/view retention:

```cpp
const auto nativeView = view.GetVkImageView();
commands.KeepAlive(view);
commands.AppendCommand([nativeView](VkCommandBuffer commandBuffer)
{
    RecordCustomCommands(commandBuffer, nativeView);
});
```

KeepAlive preserves resources rather than the facade's C++ address. Callback
references must separately remain valid until CPU recording completes. Complete
all native uses before Device/cache teardown, and keep Device and allocation
dependencies alive through final Image/ImageView release. Resource types not yet
migrated to the RHI threading policy retain their existing restrictions.

Rendering descriptions do not change Program or acceleration structure ownership. Image
layout transitions and access synchronization remain explicit. Dynamic rendering
and imageless framebuffers are outside this change. The disabled RenderGraph
path receives only call-site migration; this change does not enable it.

## Command pool ownership

`CommandPool` owns one native command pool. It is noncopyable and nonmovable,
and keeps its synchronous `Create()`, `Reset()` and
`AllocateOrGetCommandBuffer()` interfaces. Its `noexcept` destructor destroys
the native pool once, using the VkDevice saved at creation. There is no public
`Destroy()` or release alias; use scope or an external owner's `reset()` for
early release. Destruction of an empty pool does not access MyDevice.

```cpp
{
    CommandPool pool;
    CommandPoolCreateInfo info;
    info.CustomizeQueueFamilyType(QueueFamilyType::GRAPHICS);
    pool.Create(info);
    auto commandBuffer = pool.AllocateOrGetCommandBuffer(); // borrowed
    // Record, submit, and complete GPU use before leaving this scope.
}
```

Keep Device alive until every pool has been destroyed. Reset and destruction
perform no implicit GPU waits: the caller completes GPU use of all buffers
first. Destroying a native pool frees all its command buffers, without
individual Free calls ([Vulkan destruction rules](https://docs.vulkan.org/refpages/latest/refpages/source/vkDestroyCommandPool.html)).
Borrowed command-buffer handles become invalid when their pool is destroyed.
Reset invalidates their recorded contents and makes the tracked primary and
secondary buffers available for reuse; a native Reset failure leaves the Host
reuse queues unchanged.

Creation validates an empty target, an available Device and a valid queue
family before native creation. It publishes the device, pool and family only
after success. A failed creation leaves a null pool and
`VK_QUEUE_FAMILY_IGNORED`, allowing retry. Repeated Create rejects the request
and preserves the original pool and tracked buffers.

CommandPool has no thread affinity or internal lock. Independent pools may be
created, allocated from, reset and destroyed concurrently after Device
initialization. Callers exclude conflicting access to the same pool and its
command buffers, including recording; sequential transfer to another thread
is allowed. Device native forwarding maintains no pool registration table or
other shared allocation records. Device teardown and recreation still require
exclusive access relative to pool operations.

FrameSlot owns pools per queue and recording worker, publishes a lazy pool
only after successful creation, and can retry after failure. Its existing
completion path waits before resetting pools for reuse. This ownership does
not move the dynamic descriptor pool into CommandPool or change recording and
submission behavior.

## Queue synchronization and default inline execution

MyDevice serializes RHI submissions and presentation on each native `VkQueue`.
Graphics, compute, transfer and present roles that resolve to the same handle
share its lock. Calls on distinct queues may proceed concurrently. Device
`WaitIdle()` locks each unique queue once in fixed role order before waiting.
Users of borrowed raw queue handles must coordinate their calls with the RHI,
including device-idle waits. Swapchain state and public DeviceContext operations
retain their existing caller synchronization and thread-affinity requirements.

For default synchronous work, MyDevice lazily creates a private command pool,
primary command buffer and fence on the COMPUTE role's graphics-and-compute
family. Any caller thread can record and submit. The executor serializes its
own resource reuse through fence completion and holds the queue lock only
during submission. If the native fence wait fails after submission, completion
or device loss is established before the caller can release temporary resources.
Exclusive Device teardown releases the fence and pool on their creating Device.

### Submission fences and semaphores

Each `DeviceContext` owns one `SubmissionManager` with its own
`FenceAllocator` and `SemaphoreAllocator`. The context retains its owning-thread
rule. Neither allocator has thread affinity or locks. The owner serializes
submission, completion, failure cleanup and destruction on the entire manager,
even for different queues. Roles sharing a native queue also share a queue
state within the manager. Independent managers have separate records and use
the Device queue locks for native submission. These locks do not protect Host
records, borrowed synchronization objects or callback captures.

| Path | Access under the manager's exclusion |
| --- | --- |
| Construction | Initialize both allocators and map queue roles to native queues. |
| `Submit` via `SubmitQueue`, `EndFrame`, `PresentSwapchainImage` or `ExecuteCommandsAndWait` | Read and update queue progress, dependency mappings and pending completion records. Allocate binary semaphores for new dependency signals and a fence for a requested Host completion. Rollback can return both kinds of handles. External wait and signal handles are borrowed. |
| `Wait` or `Poll`, including frame reuse and immediate execution | Completing one submission may reset and recycle fences and return consumed semaphores across **all** queues covered by that completion. Run the corresponding one-shot callbacks. A timeout leaves the fence pending. |
| RenderGraph failure cleanup | `_DiscardGraphSignal` removes the mapping and clears the pending dependency. It discards an unconsumed signal after a successful drain, otherwise the allocator keeps it until teardown. |
| Context and manager destruction | Existing idle waits precede completion processing and callbacks. The manager clears dependency mappings and destroys both allocators while the Device is live. |

`CreateOrGetVkFence` and its result overload share the fence table and free
list. `FreeVkFence` resets completed fences before reuse. Semaphore `Allocate`
and `Free` share used and free lists. Return only idle, unsignaled semaphores.
`Discard` destroys an idle allocated semaphore instead of recycling it.
Allocator `Destroy` and destructors release both available and outstanding
handles synchronously without waiting. Complete native use first.

If Host bookkeeping fails during allocation, the allocator destroys an
unpublished native handle. A reused semaphore remains available if tracking
it fails. The free list grows before native creation so returning a semaphore
needs no allocation. Completion of a consumer can cover producer commands
while the producer's native fence is still pending. Check that fence before
recycling it. Completion resets the batch of ready fences before
removing records or moving callbacks. A failed reset leaves records and
callbacks pending for a retry after a recoverable error.

Use the same manager for a pending `QueueDependency` chain and for consuming
a submitted `HostFence`. Exclude conflicting access to either wrapper. A
dependency must have no pending signal on destruction. Dropping a HostFence
does not reclaim its submitted fence or callbacks. Releasing unsubmitted
captures, running callbacks or clearing completed records may release other
resources. Coordinate those dependencies, including during `StartFrame` and
context destruction.

`MyDevice::CreateVkFence`, `DestroyVkFence`, `GetFenceStatus`, `WaitForFences`,
`CreateVkSemaphore` and `DestroyVkSemaphore` forward directly without allocator
records or locks. Coordinate conflicting native uses through every alias.
`DestroyVkFence` uses null callbacks, so fences created with custom callbacks
need matching native destruction. The inline executor's private fence, the
context's per-slot acquire semaphores and the swapchain images' render-finished
semaphores are all separate from the manager's allocators. Coordinate acquire,
present and swapchain recreation with the affected images and semaphores.

## Sampler ownership

Sampler is a borrowed handle value. Create it through MyDevice's externally
synchronized creation entry point:

```cpp
Sampler sampler;
device.GetOrCreateSampler(sampler, SamplerCreateInfo{});
Sampler copy = sampler;
const auto nativeSampler = copy.GetVkSampler(); // borrowed
sampler = {}; // clears this value; the cache still owns nativeSampler
```

Sampler stores only `VkSampler` and has no public `Create()`, `Destroy()`, or
`Reset()`. Default construction produces a null handle. Copy and move copy the
handle without changing the move source. Assignment and default destruction do
not allocate or release resources, access Device state, or wait for the GPU.
Creation rejects an already initialized target without changing it. Failed
creation leaves an empty target and permits retry.

SamplerAllocator owns a cache from normalized descriptions to native handles.
Equivalent descriptions reuse the cached handle even after all wrappers have
disappeared. MyDevice destroys the entire cache during device teardown; there
is no per-wrapper release, Reset, or eviction. Each cache entry balances one
successful native creation, including entries whose handle values are equal.
Failure to publish a cache entry immediately rolls back that native creation.

The allocator has no internal locks. Callers exclude concurrent access to the
same sampler cache, including creation, lookup, and cache destruction. Sampler
value operations access no cache and may run on independent values on other
threads. Conflicting accesses to the same wrapper still require exclusion.

Borrowed values do not keep MyDevice alive. Finish all native uses, including
GPU execution, before its sampler cache is destroyed. Values may still exist
afterward, but their handles must not be used with Vulkan; no validity tracking
is added. Their subsequent destruction remains a host-only operation.

DescriptorSetDesc and ShaderResources still borrow the Sampler wrapper by
reference. That wrapper must remain alive and stable through host description
resolution and descriptor-write construction. After the native handle has been
copied into descriptors, its validity follows the Device cache's lifetime.

## Descriptor set layout ownership

DescriptorSetLayout borrows a native handle from the Device cache and owns a
snapshot of its binding metadata. Create a value through the Device:

```cpp
DescriptorSetLayoutCreateInfo info;
info.SetBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
DescriptorSetLayout layout;
device.GetOrCreateDescriptorSetLayout(layout, info);
auto copy = layout;
layout = {}; // clears this value; copy retains its handle and binding metadata
```

There is no object-level Create, Destroy or Reset. Copy and move preserve the
existing value semantics; their resulting values own their binding information.
Assignment and destruction release only host storage and never access the
Device or cache. Clear a value with assignment to `{}`. Creating into a nonempty
target is rejected without changing it; a failed creation leaves an empty target
and permits retry. The input description may be modified or destroyed afterward.

Equivalent descriptions share a native layout regardless of binding insertion
order. Native layouts, including empty ones used for sparse set indices, remain
cached after all wrappers disappear. Device teardown destroys the cache; wrapper
values do not keep it alive. Complete every native use before cache destruction.
Surviving wrappers are safe to clear or destroy, but their old handles are
invalid and no validity tracking is provided.

Callers serialize creation, cache lookup and cache destruction on the same
Device descriptor-layout cache. Independent wrapper operations access no cache
and may run on other threads; modifying the same wrapper still requires
exclusion. This synchronization is separate from the sampler cache and from
descriptor-pool allocation and release. Other resource classes retain their
existing restrictions until their own migration.

DescriptorSetLayoutCreateInfo does not require a new Finalize step. Device
creation sorts directly supplied bindings and reuses the immutable ordered
binding arrays already prepared by PipelineLayoutCreateInfo::Finalize. Its
public allocator getter is removed; internal cache access stays behind the
Device creation entry point.

## Pipeline layout ownership

Create a PipelineLayout with
`device.GetOrCreatePipelineLayout(layout, finalizedInfo)`. The wrapper owns its
descriptor-layout values, binding and push-constant snapshots, resource names
and ambiguous-name set. It borrows a native pipeline layout owned by the Device
cache. Native identity uses the complete ordered set-layout and push-constant
description; reflection names belong to each wrapper and do not affect reuse.

There is no public Create, Destroy or Reset. Copying, moving, clearing with
`layout = {}` and destruction access only host storage. Moved-to values retain
their metadata; no additional moved-from state guarantee is made. Modifying or
destroying the source CreateInfo does not change an existing wrapper.

Creation rejects unfinalized input, a nonempty target, an unavailable Device or
required allocator, and push constants exceeding cached device limits before
native creation. A nonempty target remains unchanged on rejection. Creation
into an empty target publishes its handle and metadata only on success, so
failure permits retry. Child descriptor layouts already published to their
cache remain cached after an outer failure. Failure to publish a newly created
native pipeline layout immediately destroys that native object.

Callers serialize creation and lookup with all other accesses to the same
pipeline-layout cache and, when child layouts are needed, descriptor-layout
cache, including cache teardown. Allocators have no internal locks. Independent
wrapper operations access neither cache; conflicting accesses to the same
wrapper require exclusion. This does not require one global Device lock.

The cache retains native layouts until Device teardown. Complete all native
uses, including GPU execution, before cache destruction. Wrappers do not retain
the Device; surviving wrappers may safely be cleared or destroyed, but their
old handles are invalid and have no validity tracking.

## Shader module ownership

Internal `ShaderModule` wrappers borrow VkShaderModule from the Device's private
`VulkanDetail::ShaderModuleAllocator` and retain their own immutable
`shared_ptr<const ShaderReflector>` snapshot. They are default constructible,
noncopyable/nonmovable and have a default `noexcept` destructor, with no
Create/Destroy or release alias. GetShaderStageInfo/GetEntryReflection continue
to use the wrapper's reflection; entry names and returned references remain
valid while that snapshot is retained. Wrapper cleanup never accesses Device.

MyDevice's private `_GetOrCreateShaderModule` is used by Compute creation and the
shared `ShaderDetail::CreateStages` helper. It requires finalized input, an empty
target, initialized Device/cache and native entrypoints. Code and reflection
come from the existing snapshot without file I/O or additional reflection. Only
after obtaining a native handle does it publish the wrapper with nonthrowing
assignments. Rejected or failed creation leaves an empty target; duplicate
creation preserves the old handle and reflection.

The cache owns native handles and a copy of each complete SPIR-V key. Hashes
select buckets; full word comparison decides equality. Paths, stage/entry-name
parameters and reflection addresses are not independent cache-key fields.
Identical code across files and Programs shares native handles; reloading changed
code at the same path creates a new cache entry without invalidating existing
wrappers. Native flags remain zero and pNext remains null.

Failed native creation never adopts its output. Failed cache publication destroys
only the new unpublished module. Already published modules remain cached when a
later Program creation step fails and are reused by retries. Each successful
cached native creation is destroyed once; there is no per-wrapper native Free,
cache eviction, public cache getter, runtime Reset or deferred cleanup.

Callers serialize accesses to this cache, including creation, lookup and teardown;
it has no internal mutex. Module destruction only drops Host references, while
the Program's pipeline cleanup retains its existing shared-state requirements.
Graphics lazy pipeline creation uses acquired module handles, and Record does not
query or create modules. Finalize remains pure Host. Device teardown destroys
cached modules after pipeline caches and before VkDevice, without an implicit
GPU wait. The wrapper does not retain Device; after cache teardown its old native
handle must not be used, although Host-only wrapper cleanup is still valid.

All three ShaderPrograms are created synchronously through MyDevice entries and
have no public Create, Destroy or Reset. Programs own their internal module
wrappers and Host metadata; native module, pipeline and layout handles belong to
Device caches. Destruction drops wrappers and borrowed handles synchronously;
it does not wait for GPU work or retain submitted resources. Destroy Program
instances before Device/cache teardown and complete their GPU uses first.

## Shader program ownership

Create with `device.CreateComputeShaderProgram(program, finalizedInfo)`. The
Program owns its ShaderModule wrapper, retains its own PipelineLayout metadata and
borrows native module/pipeline/layout handles from Device caches. It cannot be copied or moved and has
no public Create, Destroy or Reset. Use scope exit or an owning `unique_ptr.reset()`
to release it. Input descriptions may be reset, modified or destroyed after
successful creation without changing the Program's reflection or native handles.

Creation validates finalized input, an empty output, a live Device, initialized
shader-module, descriptor-layout, pipeline-layout and compute pipeline allocators, and cached
device push-constant limits before native calls. Work completes synchronously in
a temporary Program; only a fully created result is transferred to the output
using nonthrowing member transfers. Failure releases temporary owned resources,
leaves the output unchanged and permits retry. Module and layout entries already
published remain cached.

Callers coordinate creation with all other accesses to the shader-module cache,
both layout caches, the compute pipeline cache and the supplied VkPipelineCache,
including cache teardown. Destruction releases the module's Host wrapper and uses the existing
DestroyPipeline path to clear the pipeline borrow. That path searches the graphics
cache first, then compute, and ray tracing if earlier searches miss. Callers must
also synchronize those cache reads with conflicting accesses. PipelineLayout
metadata cleanup accesses only host storage. There are no internal locks or
thread affinity; exclude conflicting access to the same Program and keep creation
inputs stable. Independent operations using independent shared state may proceed
concurrently without a global Device lock.

An empty Program's destructor does not access Device. A successfully created
Program must be destroyed while its Device and relevant caches remain alive.
Native module/pipeline/layout resources stay cached until their owning caches are
destroyed. Program creation/destruction does not wait for the GPU, enqueue work
or change command recording, submission or resource retention. Complete native
uses before destroying the Program and before Device/cache teardown.

## Graphics pipeline cache

`MyDevice::CreateGraphicsPipeline` with null allocation callbacks returns a
borrowed pipeline. The Device's graphics allocator owns each successful native
creation until cache teardown. For a cached handle, `DestroyPipeline` leaves
the native pipeline in the cache and the caller's handle value unchanged.
Custom allocation callbacks bypass this cache.

The allocator uses a 64-bit hash to select candidates and compares the entire
owned key before reusing a handle. The key captures shader stages, entry names,
specialization maps and data, fixed-function and dynamic state, flags, layout,
render pass, subpass and base pipeline inputs. Array order and scalar bit
patterns are significant, so equivalent Vulkan encodings can occupy separate
entries. Dynamic viewports and scissors omit their ignored arrays.

Native handles identify objects by value. Callers must prevent handle reuse for
different objects while those values identify cached inputs. Device-owned
modules, layouts and render passes live through pipeline cache teardown.
Caller arrays, strings and structures need only remain stable through the
synchronous call. Non-null graphics
`pNext` chains, including those on nested states and stages, are unsupported
and rejected before lookup.

Callers externally synchronize graphics pipeline creation and lookup with all
other accesses to that cache, including release probes and teardown. They also
synchronize all accesses to any supplied `VkPipelineCache`. It assists native
creation on a miss and is independent of pipeline identity. The allocator
provides no locking, submission or GPU wait. Complete GPU uses before teardown.

## Compute and ray tracing pipeline caches

With null allocation callbacks, `MyDevice::CreateComputePipeline` and
`MyDevice::CreateRayTracingPipeline` return handles borrowed from separate
Device caches. Custom allocation callbacks bypass these caches. Each cache
uses a 64-bit hash to select candidates and compares the entire owned key
before reusing a handle. A failed native call publishes nothing. If publication
throws, the allocator destroys the new pipeline immediately.

Both keys include flags, layout, base pipeline handle and index, and each
shader stage's flags, stage, module, entry name, specialization map and data.
Ray tracing also includes ordered stages and shader groups, recursion depth,
library handles, interface payload and hit attribute limits, and dynamic state.
Array order and optional structure presence matter. Native handles identify
objects by value. Callers must prevent handle reuse for different objects
while those values identify cached inputs, including pipeline libraries.

The only supported `pNext` is a single top-level ray tracing
`VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV`. Its absence,
explicit `VK_FALSE` and `VK_TRUE` are distinct. The allocators reject other
chains, including nested ones, and shader group capture/replay handles before
lookup.

Ray tracing creation is synchronous. `MyDevice::CreateRayTracingPipeline`
rejects a non-null deferred operation before lookup. Keep input structures
and backing storage stable through the call. The caches copy key data on
the CPU and retain no caller pointers. A supplied `VkPipelineCache` is
forwarded on a miss and does not affect identity. Only `VK_SUCCESS`
publishes a pipeline.

Callers serialize creation, lookup, release probes and teardown for each cache
they access, and synchronize the supplied `VkPipelineCache` separately.
`DestroyPipeline` with null callbacks searches graphics, compute and ray tracing
in order until a match. Cached pipelines remain alive until teardown. Complete
GPU uses before teardown. Neither allocator locks, submits work or waits.

## Graphics and RayTracing programs

Create with `device.CreateGraphicsShaderProgram(program, finalizedInfo)` or
`device.CreateRayTracingShaderProgram(program, finalizedInfo)`. Both APIs require
finalized input, an empty target, a live Device and initialized required
allocators. They construct a temporary Program and publish only after successful
completion. Failures leave the output empty and retryable. Both wrapper types are
noncopyable and nonmovable; scope exit or an owning `unique_ptr.reset()` releases
them.

Graphics creation checks allocator readiness and accesses the module and
layout caches. With a default render pass it checks the render-target cache
under its mutex. With automatic vertex input as well, it materializes the
default pipeline using the native render-pass and graphics pipeline caches.
`GetVkPipeline(state)` remains lazy and mutates both Program-local PSO state and
the Device Graphics pipeline cache. Program cleanup consults pipeline caches and
drops CPU render-pass snapshots; callers serialize those operations with related
creation, lookup, release and teardown, plus conflicting access to that Program.
The render-target mutex does not synchronize these other caches or Program state.

RayTracing creation accesses shader-module, descriptor-layout and pipeline-layout caches, the
RayTracing pipeline cache and the supplied `VkPipelineCache`. Group handles and
named host metadata are prepared before publishing the Program. If handle
retrieval fails after native pipeline creation, that pipeline remains owned by
the Device cache. A retry is allowed; module handles already cached are reused,
so identical inputs can also reuse an existing pipeline under its current key.
Cleanup follows `DestroyPipeline`, which probes the Graphics, Compute and
RayTracing caches. Include these reads in caller synchronization during
creation rollback as well as normal destruction.

Program state and module/pipeline/layout caches have no internal locks. Independent
work may proceed when it uses independent shared state. The rendering cache's
dedicated mutex does not introduce a global Device lock. Device initialization,
destruction and recreation require exclusive access relative to these operations.
