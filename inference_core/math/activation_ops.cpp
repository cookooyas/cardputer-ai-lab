#include "activation_ops.h"

namespace tinyai
{

    float relu(float value)
    {

        return value > 0.0f
                   ? value
                   : 0.0f;
    }

}