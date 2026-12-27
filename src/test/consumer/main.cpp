#include <my_vulkan/resource/buffer.h>

static_assert(__cplusplus >= 202002L);

auto main() -> int
{
	const Buffer buffer;
	return buffer.IsValid() ? 1 : 0;
}
