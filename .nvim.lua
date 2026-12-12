local dap = require("dap")
local lldb_dap = vim.fn.exepath("xcrun -f lldb-dap")

dap.adapters.lldb = {
	type = "executable",
	command = lldb_dap,
}
dap.configurations.odin = {
	{
		type = "lldb",
		request = "launch",
		name = "Odin Debug",
		program = root .. "/app",
		cwd = root,
		args = {},
		stopOnEntry = false,
		preRunCommands = {
			"command script import " .. root .. "/dev-util/odin_lldb.py",
		},
	},
}
