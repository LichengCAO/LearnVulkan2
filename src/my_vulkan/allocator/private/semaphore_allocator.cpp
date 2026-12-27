#include "semaphore_allocator.h"
#include "device.h"

SemaphoreAllocator::~SemaphoreAllocator()
{
	Destroy();
}

auto SemaphoreAllocator::Create()->void
{
	CHECK_TRUE(!m_created, "Semaphore allocator is already created!");
	m_vkDevice = MyDevice::GetInstance().GetVkDevice();
	CHECK_TRUE(m_vkDevice != VK_NULL_HANDLE, "Invalid semaphore allocator device!");
	m_created = true;
}

auto SemaphoreAllocator::Allocate()->VkSemaphore
{
	CHECK_TRUE(m_created, "Semaphore allocator is not created!");

	VkSemaphore semaphore = VK_NULL_HANDLE;
	const bool reuse = !m_freeList.empty();
	if (reuse)
	{
		semaphore = m_freeList.back();
	}
	else
	{
		// Reserve space for every owned handle so retirement and rollback
		// can return semaphores without allocating.
		const size_t capacity = m_freeList.capacity();
		if (m_usedList.size() == capacity)
		{
			const size_t limit = m_freeList.max_size();
			CHECK_TRUE(capacity < limit, "Too many semaphores!");
			m_freeList.reserve(capacity > (limit - 1) / 2 ? limit : 2 * capacity + 1);
		}
		VkSemaphoreCreateInfo createInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		VK_CHECK(
			vkCreateSemaphore(m_vkDevice, &createInfo, nullptr, &semaphore),
			"Failed to create semaphore!");
	}

	try
	{
		CHECK_TRUE(m_usedList.emplace(semaphore).second, "Semaphore is already allocated!");
	}
	catch (...)
	{
		if (!reuse) vkDestroySemaphore(m_vkDevice, semaphore, nullptr);
		throw;
	}
	if (reuse) m_freeList.pop_back();

	return semaphore;
}

auto SemaphoreAllocator::Free(VkSemaphore inSemaphore)->void
{
	CHECK_TRUE(m_created, "Semaphore allocator is not created!");
	CHECK_TRUE(inSemaphore != VK_NULL_HANDLE, "Cannot free null semaphore!");

	const auto iter = m_usedList.find(inSemaphore);
	CHECK_TRUE(iter != m_usedList.end(), "Semaphore allocator doesn't have this allocated semaphore!");

	m_usedList.erase(iter);
	m_freeList.push_back(inSemaphore);
}

auto SemaphoreAllocator::Discard(VkSemaphore inSemaphore)->void
{
	CHECK_TRUE(m_created, "Semaphore allocator is not created!");
	CHECK_TRUE(inSemaphore != VK_NULL_HANDLE, "Cannot discard null semaphore!");

	const auto iter = m_usedList.find(inSemaphore);
	CHECK_TRUE(iter != m_usedList.end(), "Semaphore allocator doesn't have this allocated semaphore!");
	m_usedList.erase(iter);
	vkDestroySemaphore(m_vkDevice, inSemaphore, nullptr);
}

auto SemaphoreAllocator::Destroy()->void
{
	if (!m_created)
	{
		return;
	}

	if (m_vkDevice != VK_NULL_HANDLE)
	{
		for (VkSemaphore semaphore : m_freeList)
		{
			vkDestroySemaphore(m_vkDevice, semaphore, nullptr);
		}

		for (VkSemaphore semaphore : m_usedList)
		{
			vkDestroySemaphore(m_vkDevice, semaphore, nullptr);
		}
	}

	m_freeList.clear();
	m_usedList.clear();
	m_vkDevice = VK_NULL_HANDLE;
	m_created = false;
}
