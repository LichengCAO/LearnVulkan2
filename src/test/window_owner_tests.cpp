#include "my_vulkan/device.h"

#include <set>
#include <string_view>
#include <utility>

// This executable supplies GLFW itself, leaving the null-platform suite independent.
struct GLFWwindow
{
    void* user = nullptr;
    GLFWframebuffersizefun resize = nullptr;
    GLFWcursorposfun cursor = nullptr;
    int close = GLFW_FALSE;
    std::set<int> keys;
    std::set<int> buttons;
};

namespace
{
struct GlfwState
{
    GLFWwindow window;
    bool failInit = false, failCreate = false;
    bool initialized = false, live = false, invalid = false;
    bool noApi = false, resizable = false;
    int inits = 0, creates = 0, destroys = 0, terminations = 0;
    int polls = 0, waits = 0, idleCalls = 0;
} stub;

auto CheckedWindow(GLFWwindow* window) -> GLFWwindow&
{
    if (!stub.live || window != &stub.window) stub.invalid = true;
    return stub.window;
}

auto VKAPI_PTR StopAtIdle(VkDevice) -> VkResult
{
    ++stub.idleCalls;
    return VK_ERROR_DEVICE_LOST; // Stop before any surface queries.
}

void ExpectFailure(auto action)
{
    try { action(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Expected failure was not reported!");
}
}

extern "C"
{
auto glfwInit() -> int
{
    ++stub.inits;
    stub.initialized = !stub.failInit;
    return stub.initialized ? GLFW_TRUE : GLFW_FALSE;
}

void glfwTerminate()
{
    if (!stub.initialized || stub.live) stub.invalid = true;
    ++stub.terminations;
    stub.initialized = stub.noApi = stub.resizable = false;
}

void glfwWindowHint(int hint, int value)
{
    if (!stub.initialized) stub.invalid = true;
    if (hint == GLFW_CLIENT_API) stub.noApi = value == GLFW_NO_API;
    if (hint == GLFW_RESIZABLE) stub.resizable = value == GLFW_TRUE;
}

auto glfwCreateWindow(int width, int height, const char* title, GLFWmonitor* monitor, GLFWwindow* share) -> GLFWwindow*
{
    ++stub.creates;
    if (!stub.initialized || stub.live || !stub.noApi || !stub.resizable || monitor || share ||
        width != 800 || height != 600 || !title || std::string_view(title) != "My Vulkan")
        stub.invalid = true;
    if (stub.failCreate) return nullptr;
    stub.live = true;
    stub.window = {};
    return &stub.window;
}

void glfwDestroyWindow(GLFWwindow* window)
{
    CheckedWindow(window);
    ++stub.destroys;
    stub.live = false;
}

void glfwSetWindowUserPointer(GLFWwindow* window, void* pointer) { CheckedWindow(window).user = pointer; }
auto glfwGetWindowUserPointer(GLFWwindow* window) -> void* { return CheckedWindow(window).user; }

auto glfwSetFramebufferSizeCallback(GLFWwindow* window, GLFWframebuffersizefun callback) -> GLFWframebuffersizefun
{
    return std::exchange(CheckedWindow(window).resize, callback);
}

auto glfwSetCursorPosCallback(GLFWwindow* window, GLFWcursorposfun callback) -> GLFWcursorposfun
{
    return std::exchange(CheckedWindow(window).cursor, callback);
}

auto glfwWindowShouldClose(GLFWwindow* window) -> int { return CheckedWindow(window).close; }
void glfwPollEvents() { ++stub.polls; }
auto glfwGetTime() -> double { return 12.25; }
auto glfwGetKey(GLFWwindow* window, int key) -> int
{
    return CheckedWindow(window).keys.contains(key) ? GLFW_PRESS : GLFW_RELEASE;
}
auto glfwGetMouseButton(GLFWwindow* window, int button) -> int
{
    return CheckedWindow(window).buttons.contains(button) ? GLFW_PRESS : GLFW_RELEASE;
}

void glfwGetFramebufferSize(GLFWwindow* window, int* width, int* height)
{
    CheckedWindow(window);
    *width = stub.waits ? 800 : 0;
    *height = 600;
}

void glfwWaitEvents()
{
    ++stub.waits;
    stub.window.resize(&stub.window, 800, 600);
}

// The core suite supplies glfwCreateWindowSurface and the Vulkan loader.
auto glfwGetRequiredInstanceExtensions(uint32_t* count) -> const char**
{
    static const char* extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME};
    *count = 1;
    return extensions;
}
}

namespace
{
void CheckInput(const MyDevice& device)
{
    auto* window = device.GetWindow();
    CHECK_TRUE(window && window->user && window->resize && window->cursor, "Missing window callbacks!");
    CHECK_TRUE(!device.NeedCloseWindow() && device.GetTime() == 12.25 && stub.polls == 0);
    device.StartFrame();
    window->close = GLFW_TRUE;
    CHECK_TRUE(stub.polls == 1 && device.NeedCloseWindow());

    window->cursor(window, 17.5, -4.25);
    window->keys = {GLFW_KEY_W, GLFW_KEY_A, GLFW_KEY_E};
    window->buttons = {GLFW_MOUSE_BUTTON_LEFT};
    const auto first = device.GetUserInput();
    window->keys = {GLFW_KEY_S, GLFW_KEY_D, GLFW_KEY_Q};
    window->buttons = {GLFW_MOUSE_BUTTON_RIGHT};
    const auto second = device.GetUserInput();
    window->cursor(window, 3.0, 8.5);
    const auto latest = device.GetUserInput();
    CHECK_TRUE(first.W && !first.S && first.A && !first.D && !first.Q && first.E && first.LMB && !first.RMB &&
        !second.W && second.S && !second.A && second.D && second.Q && !second.E && !second.LMB && second.RMB,
        "Keyboard and mouse buttons must be sampled on each call!");
    CHECK_TRUE(first.xPos == 17.5 && first.yPos == -4.25 && second.xPos == first.xPos && second.yPos == first.yPos &&
        latest.xPos == 3.0 && latest.yPos == 8.5 && !device.NeedRecreateSwapchain() && stub.polls == 1,
        "Cursor updates must persist between samples without modifying previous snapshots!");
}
}

struct WindowTestProbe
{
    static void Run()
    {
        MyDevice device;
        auto& owner = device.m_window;
        stub.failInit = true;
        ExpectFailure([&] { owner.Create(); });
        device.Destroy();
        CHECK_TRUE(!device.GetWindow() && stub.inits == 1 && stub.creates == 0 && stub.terminations == 0 && !stub.invalid,
            "Failed GLFW initialization must leave no cleanup pending!");

        stub.failInit = false;
        stub.failCreate = true;
        ExpectFailure([&] { owner.Create(); });
        CHECK_TRUE(!device.GetWindow() && stub.inits == 2 && stub.creates == 1 && stub.destroys == 0 &&
            stub.terminations == 1 && !stub.invalid, "Null window must roll back GLFW before returning!");
        owner.Destroy();
        stub.failCreate = false;
        owner.Create();
        owner.Create();
        CHECK_TRUE(device.GetWindow() == &stub.window && stub.inits == 3 && stub.creates == 2 &&
            stub.terminations == 1 && !stub.invalid, "Repeated creation must keep one live window!");
        CheckInput(device);

        vkDeviceWaitIdle = StopAtIdle;
        stub.window.resize(device.GetWindow(), 0, 600);
        CHECK_TRUE(device.NeedRecreateSwapchain() && stub.waits == 0 && stub.idleCalls == 0,
            "Resize callbacks must signal without waiting!");
        device.RecreateSwapchain();
        CHECK_TRUE(stub.waits == 0 && stub.idleCalls == 0, "A closing window must not wait for a resize!");
        stub.window.close = GLFW_FALSE;
        ExpectFailure([&] { device.RecreateSwapchain(); });
        CHECK_TRUE(stub.waits == 1 && stub.idleCalls == 1 && device.NeedRecreateSwapchain(),
            "A failed recreation must preserve the pending resize!");

        device.Destroy();
        device.Destroy();
        CHECK_TRUE(!device.GetWindow() && !device.NeedRecreateSwapchain() && stub.destroys == 1 &&
            stub.terminations == 2 && !stub.invalid, "Destroy must release the window once before terminating GLFW!");
        owner.Create();
        const auto fresh = device.GetUserInput();
        CHECK_TRUE(fresh.xPos == 0.0 && fresh.yPos == 0.0 && !device.NeedRecreateSwapchain(),
            "Window recreation must start with fresh input and resize state!");
        // Leave this last window to the owner's destructor.
    }
};

void RunCoreOwnerTests();

auto main() -> int
{
    try
    {
        WindowTestProbe::Run();
        CHECK_TRUE(stub.inits == 4 && stub.creates == 3 && stub.destroys == 2 && stub.terminations == 3 &&
            !stub.initialized && !stub.live && !stub.invalid, "Unbalanced window lifetime!");
        RunCoreOwnerTests();
        CHECK_TRUE(!stub.invalid && !stub.live && !stub.initialized && stub.inits == stub.terminations + 1 &&
            stub.creates == stub.destroys + 1 && stub.idleCalls == 1, "Unbalanced window lifetime after Device tests!");
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
