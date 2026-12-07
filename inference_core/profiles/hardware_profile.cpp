#include "hardware_profile.h"

namespace tinyai
{

    HardwareProfile windows_profile()
    {

        return {
            "windows",
            16 * 1024 * 1024};
    }

    HardwareProfile cardputer_profile()
    {

        return {
            "cardputer",
            256 * 1024};
    }

}