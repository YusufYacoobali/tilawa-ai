/** This package's version; `capabilities.sdkVersion` carries it. A test keeps it equal to package.json. */
export const SDK_VERSION = "2.0.2-tilawah.6";

import source from "./engine/SOURCE.json" with { type: "json" };
export const ENGINE_REVISION = source.commit;
