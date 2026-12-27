#include "device.h"

MyDevice::WindowOwner::~WindowOwner()
{
	Destroy();
}

void MyDevice::WindowOwner::Create()
{
	if (handle) return;

	CHECK_TRUE(glfwInit() == GLFW_TRUE, "Failed to initialize GLFW!");
	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
	glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
	handle = glfwCreateWindow(800, 600, "My Vulkan", nullptr, nullptr);
	if (!handle)
	{
		glfwTerminate();
		throw std::runtime_error("Failed to create GLFW window!");
	}

	glfwSetWindowUserPointer(handle, this);
	glfwSetFramebufferSizeCallback(handle, OnFramebufferResized);
	glfwSetCursorPosCallback(handle, CursorPosCallBack);
}

void MyDevice::WindowOwner::Destroy() noexcept
{
	if (!handle) return;

	glfwDestroyWindow(handle);
	glfwTerminate();
	handle = nullptr;
	xPos = yPos = 0.0;
	framebufferResized = false;
}

void MyDevice::OnFramebufferResized(GLFWwindow* window, int, int)
{
	auto* owner = static_cast<WindowOwner*>(glfwGetWindowUserPointer(window));
	owner->framebufferResized = true;
}

void MyDevice::CursorPosCallBack(GLFWwindow* window, double x, double y)
{
	auto* owner = static_cast<WindowOwner*>(glfwGetWindowUserPointer(window));
	owner->xPos = x;
	owner->yPos = y;
}

auto MyDevice::WindowOwner::ShouldClose() const -> bool
{
	return glfwWindowShouldClose(handle);
}

void MyDevice::WindowOwner::PollEvents() const
{
	glfwPollEvents();
}

void MyDevice::WindowOwner::WaitEvents() const
{
	glfwWaitEvents();
}

auto MyDevice::WindowOwner::GetFramebufferSize() const -> std::pair<int, int>
{
	int width = 0, height = 0;
	glfwGetFramebufferSize(handle, &width, &height);
	return { width, height };
}

auto MyDevice::WindowOwner::GetUserInput() const -> UserInput
{
	UserInput input;
	input.xPos = xPos;
	input.yPos = yPos;
	input.W = glfwGetKey(handle, GLFW_KEY_W) == GLFW_PRESS;
	input.S = glfwGetKey(handle, GLFW_KEY_S) == GLFW_PRESS;
	input.A = glfwGetKey(handle, GLFW_KEY_A) == GLFW_PRESS;
	input.D = glfwGetKey(handle, GLFW_KEY_D) == GLFW_PRESS;
	input.Q = glfwGetKey(handle, GLFW_KEY_Q) == GLFW_PRESS;
	input.E = glfwGetKey(handle, GLFW_KEY_E) == GLFW_PRESS;
	input.LMB = glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
	input.RMB = glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
	return input;
}

auto MyDevice::WindowOwner::GetTime() const -> double
{
	return glfwGetTime();
}

auto MyDevice::GetWindow() const noexcept -> GLFWwindow*
{
	return m_window.handle;
}

auto MyDevice::NeedCloseWindow() const -> bool
{
	return m_window.ShouldClose();
}

void MyDevice::StartFrame() const
{
	m_window.PollEvents();
}

auto MyDevice::GetUserInput() const -> UserInput
{
	return m_window.GetUserInput();
}

auto MyDevice::GetTime() const -> double
{
	return m_window.GetTime();
}
