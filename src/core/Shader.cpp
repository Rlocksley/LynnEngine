#include "Shader.hpp"
#include "Device.hpp"

namespace Lynn::Core {

    Shader::Shader(const std::string& filePath) {
        std::ifstream file(filePath, std::ios::ate | std::ios::binary);
        LYNN_ASSERT(file.is_open(), "Shader", "Shader", "Failed to open SPIR-V shader file: " + filePath);
        const size_t fileSize = static_cast<size_t>(file.tellg());
        LYNN_ASSERT(fileSize > 0 && (fileSize % 4 == 0), "Shader", "Shader", "Invalid SPIR-V size: " + filePath);
        code.resize(fileSize);
        file.seekg(0);
        file.read(code.data(), static_cast<std::streamsize>(fileSize));
        file.close();
    }

    VkShaderModule Shader::createShaderModule() const {
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = code.size();
        ci.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkShaderModule mod = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(
            vkCreateShaderModule(vkDevice, &ci, nullptr, &mod),
            "Shader::createShaderModule", "vkCreateShaderModule");
        return mod;
    }

} // namespace Lynn::Core
